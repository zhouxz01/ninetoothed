"""2D row-wise elementwise, broadcast, and batched reduction planning for AscendC."""

from __future__ import annotations

from ninetoothed.backends.emitters._ascendc_vec_body import _lower_ssa_vector_body
from ninetoothed.backends.emitters._ascendc_vec_dma import (
    _MAX_AIV_CORES,
    _SUPPORTED_DTYPES,
    _UB_BUDGET_BYTES,
    AscendCVectorPlan,
    _emit_dma_in,
    _emit_dma_out,
    _norm_dtype,
    _safe_alias_guard,
    _tensor_app_shape,
    _tensor_layout_ops,
    _tensor_source_shape,
    _tensor_source_strides,
)
from ninetoothed.backends.emitters.expressions import c_integer_expr


def _try_plan_2d_row(
    context,
    operations,
    gm: dict[str, str],
    tensor_inputs: tuple[str, ...],
    scalar_inputs: tuple[str, ...],
    tensor_outputs: tuple[str, ...],
) -> AscendCVectorPlan | None:
    ref_m = None
    ref_n = None
    ref_b = None
    row_2d_inputs = []
    bcast_1d_inputs = []
    extra_shape_guards = []

    for out in tensor_outputs:
        info = context.tensors[out]
        attrs = info.attrs or {}

        if attrs.get("source_ndim") != 2 or _tensor_layout_ops(info) != ("tile",):
            return None

        shape = _tensor_source_shape(info)
        app = _tensor_app_shape(info)

        if not shape or len(shape) != 2 or len(app) != 2 or app[0] != "1":
            return None

        if ref_m is None:
            ref_m, ref_n, ref_b = shape[0], shape[1], app[1]
        else:
            if app[1] != ref_b:
                return None

            if shape[0] != ref_m:
                extra_shape_guards.append(
                    f"(({c_integer_expr(shape[0])}) == ({c_integer_expr(ref_m)}))"
                )

            if shape[1] != ref_n:
                extra_shape_guards.append(
                    f"(({c_integer_expr(shape[1])}) == ({c_integer_expr(ref_n)}))"
                )

    if ref_m is None or ref_n is None or ref_b is None:
        return None

    for inp in tensor_inputs:
        info = context.tensors[inp]
        attrs = info.attrs or {}
        sndim = attrs.get("source_ndim")
        lops = _tensor_layout_ops(info)
        shape = _tensor_source_shape(info)
        app = _tensor_app_shape(info)

        if (
            sndim == 2
            and lops == ("tile",)
            and shape
            and len(shape) == 2
            and app == ("1", ref_b)
        ):
            if shape[0] != ref_m:
                extra_shape_guards.append(
                    f"(({c_integer_expr(shape[0])}) == ({c_integer_expr(ref_m)}))"
                )

            if shape[1] != ref_n:
                extra_shape_guards.append(
                    f"(({c_integer_expr(shape[1])}) == ({c_integer_expr(ref_n)}))"
                )

            row_2d_inputs.append(inp)
        elif (
            sndim == 1
            and set(lops) == {"tile", "expand"}
            and shape
            and len(shape) == 1
            and app == (ref_b,)
        ):
            if shape[0] != ref_n:
                extra_shape_guards.append(
                    f"(({c_integer_expr(shape[0])}) == ({c_integer_expr(ref_n)}))"
                )

            bcast_1d_inputs.append(inp)
        else:
            return None

    m_expr = c_integer_expr(ref_m)
    n_expr = c_integer_expr(ref_n)
    b_expr = c_integer_expr(ref_b)

    has_red = any(op.opcode.startswith("reduce.") for op in operations)
    uses_app_cols = any(
        op.opcode == "shape.dim"
        and not (getattr(op, "attrs", {}) or {}).get("source", False)
        for op in operations
    )

    elem_bytes = {}
    span_elems = {}
    row_strides = {}
    guard_terms = [
        f"(({m_expr}) > 0)",
        f"(({n_expr}) > 0)",
        *extra_shape_guards,
    ]

    for name in (*row_2d_inputs, *tensor_outputs):
        info = context.tensors[name]
        dtype = _norm_dtype(info.dtype)
        elem_bytes[name] = _SUPPORTED_DTYPES[dtype][1]
        strides = _tensor_source_strides(info)

        if len(strides) == 2:
            s0 = c_integer_expr(strides[0])
            s1 = c_integer_expr(strides[1])
            guard_terms.append(f"(({s1}) == 1)")
            guard_terms.append(f"(({m_expr}) == 1 || ({s0}) >= ({n_expr}))")
            row_strides[name] = s0
            span_elems[name] = f"((({m_expr}) - 1) * ({s0}) + ({n_expr}))"
        else:
            row_strides[name] = n_expr
            span_elems[name] = f"(({m_expr}) * ({n_expr}))"

    for name in bcast_1d_inputs:
        info = context.tensors[name]
        dtype = _norm_dtype(info.dtype)
        elem_bytes[name] = _SUPPORTED_DTYPES[dtype][1]
        strides = _tensor_source_strides(info)

        if strides:
            guard_terms.append(f"(({c_integer_expr(strides[0])}) == 1)")

        span_elems[name] = n_expr

    same_domain: dict[tuple[str, str], str] = {}

    for out in tensor_outputs:
        for inp in row_2d_inputs:
            if elem_bytes[out] == elem_bytes[inp]:
                if row_strides[out] == row_strides[inp]:
                    same_domain[(out, inp)] = ""
                else:
                    same_domain[(out, inp)] = (
                        f"({m_expr}) == 1 || ({row_strides[out]}) == ({row_strides[inp]})"
                    )

    guard_terms.append(
        _safe_alias_guard(
            gm,
            (*row_2d_inputs, *bcast_1d_inputs),
            tensor_outputs,
            elem_bytes,
            span_elems,
            same_domain,
        )
    )

    if not has_red:
        return _build_2d_elementwise_plan(
            context,
            operations,
            gm,
            row_2d_inputs=tuple(row_2d_inputs),
            bcast_1d_inputs=tuple(bcast_1d_inputs),
            scalar_inputs=scalar_inputs,
            tensor_outputs=tensor_outputs,
            row_strides=row_strides,
            m_expr=m_expr,
            n_expr=n_expr,
            b_expr=b_expr,
            uses_app_cols=uses_app_cols,
            guard_terms=guard_terms,
        )

    return _build_2d_batched_reduction_plan(
        context,
        operations,
        gm,
        row_2d_inputs=tuple(row_2d_inputs),
        bcast_1d_inputs=tuple(bcast_1d_inputs),
        scalar_inputs=scalar_inputs,
        tensor_outputs=tensor_outputs,
        row_strides=row_strides,
        m_expr=m_expr,
        n_expr=n_expr,
        b_expr=b_expr,
        guard_terms=guard_terms,
    )


def _build_2d_elementwise_plan(
    context,
    operations,
    gm: dict[str, str],
    *,
    row_2d_inputs: tuple[str, ...],
    bcast_1d_inputs: tuple[str, ...],
    scalar_inputs: tuple[str, ...],
    tensor_outputs: tuple[str, ...],
    row_strides: dict[str, str],
    m_expr: str,
    n_expr: str,
    b_expr: str,
    uses_app_cols: bool,
    guard_terms: list[str],
) -> AscendCVectorPlan | None:
    lowered = _lower_ssa_vector_body(
        context,
        operations,
        tensor_inputs=row_2d_inputs,
        broadcast_1d_inputs=bcast_1d_inputs,
        scalar_inputs=scalar_inputs,
        tensor_outputs=tensor_outputs,
        cols_expr="nt_cur_cnt",
        app_cols_expr=b_expr,
        aligned_var="nt_aligned",
        is_row_reduction=True,
    )

    if lowered is None:
        return None

    n_f32_slots, io_specs, compute_lines = lowered
    bc_names = {f"nt_io_{n}" for n in bcast_1d_inputs} | {
        f"nt_bc_f_{n}" for n in bcast_1d_inputs
    }
    bc_bytes = sum(b for vn, _, b in io_specs if vn in bc_names)
    row_io_bytes = sum(b for vn, _, b in io_specs if vn not in bc_names)
    work_bytes = n_f32_slots * 4
    # Double-buffer row I/O and single-buffer 1D broadcasts.
    bytes_per_elem = bc_bytes + row_io_bytes * 2 + work_bytes

    if bytes_per_elem <= 0:
        return None

    chunk = min(8192, ((_UB_BUDGET_BYTES - 512) // bytes_per_elem) // 64 * 64)

    if chunk < 64:
        return None

    if uses_app_cols:
        guard_terms.append(f"(({n_expr}) <= ({b_expr}))")

    # With at least 48 rows, split rows across 48 cores and load each 1D bias tile once per core.
    # With fewer rows, split columns into tiles of at least 4,096 elements to limit core launches.
    lines = [
        "int64_t nt_bid = (int64_t)GetBlockIdx();",
        "int64_t nt_bnum = (int64_t)GetBlockNum();",
        f"int64_t nt_rows = {m_expr};",
        f"int64_t nt_cols = {n_expr};",
        f"constexpr int64_t NT_CHUNK = {chunk};",
        "int64_t nt_r0 = 0, nt_r1 = nt_rows;",
        "int64_t nt_c0 = 0, nt_c1 = nt_cols;",
        "if (nt_rows >= nt_bnum) {",
        "    int64_t nt_rper = (nt_rows + nt_bnum - 1) / nt_bnum;",
        "    nt_r0 = nt_bid * nt_rper;",
        "    nt_r1 = nt_r0 + nt_rper;",
        "    if (nt_r1 > nt_rows) nt_r1 = nt_rows;",
        "} else {",
        "    int64_t nt_cper = (((nt_cols + nt_bnum - 1) / nt_bnum + 15) / 16) * 16;",
        "    nt_c0 = nt_bid * nt_cper;",
        "    nt_c1 = nt_c0 + nt_cper;",
        "    if (nt_c1 > nt_cols) nt_c1 = nt_cols;",
        "}",
        "if (nt_r0 >= nt_r1 || nt_c0 >= nt_c1) return;",
        "int64_t nt_cspan = nt_c1 - nt_c0;",
        "int32_t nt_buf_elems = (int32_t)((nt_cspan < NT_CHUNK) ? (((nt_cspan + 63) / 64) * 64) : NT_CHUNK);",
        "TPipe nt_vpipe;",
        "TBuf<QuePosition::VECCALC> nt_vbuf;",
        f"nt_vpipe.InitBuffer(nt_vbuf, nt_buf_elems * {bytes_per_elem} + 512);",
        "LocalTensor<uint8_t> nt_raw = nt_vbuf.Get<uint8_t>();",
        "int32_t nt_off = 0;",
    ]

    for var_name, c_type, bpe in io_specs:
        if var_name in bc_names:
            lines.append(
                f"LocalTensor<{c_type}> {var_name} = nt_raw[nt_off].ReinterpretCast<{c_type}>();"
            )
            lines.append(f"nt_off += nt_buf_elems * {bpe};")
        else:
            lines.append(f"LocalTensor<{c_type}> {var_name}_db[2];")
            lines.append(
                f"{var_name}_db[0] = nt_raw[nt_off].ReinterpretCast<{c_type}>();"
            )
            lines.append(f"nt_off += nt_buf_elems * {bpe};")
            lines.append(
                f"{var_name}_db[1] = nt_raw[nt_off].ReinterpretCast<{c_type}>();"
            )
            lines.append(f"nt_off += nt_buf_elems * {bpe};")

    for s_idx in range(n_f32_slots):
        lines.append(
            f"LocalTensor<float> nt_f{s_idx} = nt_raw[nt_off].ReinterpretCast<float>();"
        )
        lines.append("nt_off += nt_buf_elems * 4;")

    for name in (*row_2d_inputs, *bcast_1d_inputs, *tensor_outputs):
        c_type = _SUPPORTED_DTYPES[_norm_dtype(context.tensors[name].dtype)][0]
        lines.append(f"GlobalTensor<{c_type}> nt_gt_{name};")
        lines.append(f"nt_gt_{name}.SetGlobalBuffer((__gm__ {c_type}*){gm[name]});")

    # Loop over rows inside each column tile and load the 1D broadcast bias once per tile.
    lines.append("for (int64_t nt_c = nt_c0; nt_c < nt_c1; nt_c += NT_CHUNK) {")
    lines.append(
        "    int32_t nt_cur_cnt = (int32_t)((nt_c1 - nt_c < NT_CHUNK) ? (nt_c1 - nt_c) : NT_CHUNK);"
    )
    lines.append("    int32_t nt_aligned = (nt_cur_cnt + 15) / 16 * 16;")

    if bcast_1d_inputs:
        lines.append(
            "    SetFlag<HardEvent::S_MTE2>(0); WaitFlag<HardEvent::S_MTE2>(0);"
        )

        for name in bcast_1d_inputs:
            c_type, bpe, _ = _SUPPORTED_DTYPES[_norm_dtype(context.tensors[name].dtype)]
            lines.extend(
                _emit_dma_in(
                    f"nt_io_{name}",
                    gm[name],
                    "nt_c",
                    "nt_cur_cnt",
                    c_type,
                    bpe,
                    "    ",
                    f"bc_{name}",
                    f"nt_gt_{name}",
                )
            )

        lines.append(
            "    SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);"
        )

        for name in bcast_1d_inputs:
            dtype = _norm_dtype(context.tensors[name].dtype)

            if dtype != "float32":
                lines.append(
                    f"    Cast(nt_bc_f_{name}, nt_io_{name}, RoundMode::CAST_NONE, nt_aligned);"
                )

        lines.append("    PipeBarrier<PIPE_V>();")

    lines.extend(
        [
            "    SetFlag<HardEvent::MTE3_MTE2>(0);",
            "    SetFlag<HardEvent::MTE3_MTE2>(1);",
            "    SetFlag<HardEvent::V_MTE2>(0);",
            "    SetFlag<HardEvent::V_MTE2>(1);",
            "    for (int64_t nt_r = nt_r0; nt_r < nt_r1; ++nt_r) {",
            "        int32_t nt_p = (int32_t)((nt_r - nt_r0) & 1);",
            "        WaitFlag<HardEvent::MTE3_MTE2>(nt_p);",
            "        WaitFlag<HardEvent::V_MTE2>(nt_p);",
        ]
    )

    for var_name, c_type, _ in io_specs:
        if var_name not in bc_names:
            lines.append(
                f"        LocalTensor<{c_type}> {var_name} = {var_name}_db[nt_p];"
            )

    for name in row_2d_inputs:
        c_type, bpe, _ = _SUPPORTED_DTYPES[_norm_dtype(context.tensors[name].dtype)]
        lines.extend(
            _emit_dma_in(
                f"nt_io_{name}",
                gm[name],
                f"nt_r * ({row_strides[name]}) + nt_c",
                "nt_cur_cnt",
                c_type,
                bpe,
                "        ",
                f"2d_{name}",
                f"nt_gt_{name}",
            )
        )

    lines.append("        SetFlag<HardEvent::MTE2_V>(nt_p);")
    lines.append("        WaitFlag<HardEvent::MTE2_V>(nt_p);")

    for cl in compute_lines:
        lines.append("        " + cl)

    lines.append("        SetFlag<HardEvent::V_MTE2>(nt_p);")
    lines.append("        SetFlag<HardEvent::V_MTE3>(nt_p);")
    lines.append("        WaitFlag<HardEvent::V_MTE3>(nt_p);")

    for name in tensor_outputs:
        _, bpe, _ = _SUPPORTED_DTYPES[_norm_dtype(context.tensors[name].dtype)]
        lines.extend(
            _emit_dma_out(
                gm[name],
                f"nt_r * ({row_strides[name]}) + nt_c",
                f"nt_io_{name}",
                "nt_cur_cnt",
                bpe,
                "        ",
                f"2d_{name}",
                f"nt_gt_{name}",
            )
        )

    lines.append("        SetFlag<HardEvent::MTE3_MTE2>(nt_p);")
    lines.append("    }")
    lines.append("    WaitFlag<HardEvent::MTE3_MTE2>(0);")
    lines.append("    WaitFlag<HardEvent::MTE3_MTE2>(1);")
    lines.append("    WaitFlag<HardEvent::V_MTE2>(0);")
    lines.append("    WaitFlag<HardEvent::V_MTE2>(1);")
    lines.append("}")

    blocks_expr = (
        f"([&]() -> uint32_t {{ int64_t _m = ({m_expr}); int64_t _n = ({n_expr}); "
        f"if (_m <= 0 || _n <= 0) return 1u; "
        f"if (_m >= {_MAX_AIV_CORES}) return {_MAX_AIV_CORES}u; "
        f"if (_m > 1) return (uint32_t)_m; "
        f"int64_t _b = (_n + 4095) / 4096; "
        f"if (_b > {_MAX_AIV_CORES}) _b = {_MAX_AIV_CORES}; "
        f"return (uint32_t)(_b < 1 ? 1 : _b); }})()"
    )

    return AscendCVectorPlan(
        mode="2d_elementwise_col_outer",
        guard=" && ".join(guard_terms),
        body="\n".join(lines),
        blocks_expr=blocks_expr,
        max_cores=_MAX_AIV_CORES,
        chunk_or_max_row=chunk,
    )


def _build_2d_batched_reduction_plan(
    context,
    operations,
    gm: dict[str, str],
    *,
    row_2d_inputs: tuple[str, ...],
    bcast_1d_inputs: tuple[str, ...],
    scalar_inputs: tuple[str, ...],
    tensor_outputs: tuple[str, ...],
    row_strides: dict[str, str],
    m_expr: str,
    n_expr: str,
    b_expr: str,
    guard_terms: list[str],
) -> AscendCVectorPlan | None:
    lowered = _lower_ssa_vector_body(
        context,
        operations,
        tensor_inputs=row_2d_inputs,
        broadcast_1d_inputs=bcast_1d_inputs,
        scalar_inputs=scalar_inputs,
        tensor_outputs=tensor_outputs,
        cols_expr="nt_cols",
        app_cols_expr=b_expr,
        aligned_var="nt_aligned",
        is_row_reduction=True,
        batched_rows=True,
    )

    if lowered is None:
        return None

    n_f32_slots, io_specs, compute_lines = lowered
    bc_names = {f"nt_io_{n}" for n in bcast_1d_inputs} | {
        f"nt_bc_f_{n}" for n in bcast_1d_inputs
    }
    bc_bytes = sum(b for vn, _, b in io_specs if vn in bc_names)
    row_io_bytes = sum(b for vn, _, b in io_specs if vn not in bc_names)
    # Per-row bytes: row IO + f32 work slots. Shared bytes: bc_bytes + red_work (4 B/elem) + red_out (256 B).
    per_row_bpe = row_io_bytes + n_f32_slots * 4
    shared_bpe = bc_bytes + 4  # Include four bytes for `nt_red_work`.
    single_row_bpe = per_row_bpe + shared_bpe

    if single_row_bpe <= 0:
        return None

    max_row = ((_UB_BUDGET_BYTES - 1024) // single_row_bpe) // 64 * 64

    if max_row < 64:
        return None

    guard_terms.append(f"(({n_expr}) <= ({b_expr}))")
    guard_terms.append(f"(({n_expr}) <= {max_row})")

    lines = [
        "int64_t nt_bid = (int64_t)GetBlockIdx();",
        "int64_t nt_bnum = (int64_t)GetBlockNum();",
        f"int64_t nt_rows = {m_expr};",
        f"int64_t nt_cols = {n_expr};",
        "int64_t nt_per = (nt_rows + nt_bnum - 1) / nt_bnum;",
        "int64_t nt_r0 = nt_bid * nt_per;",
        "int64_t nt_r1 = nt_r0 + nt_per;",
        "if (nt_r1 > nt_rows) nt_r1 = nt_rows;",
        "if (nt_r0 >= nt_r1) return;",
        "int32_t nt_aligned = (int32_t)(((nt_cols + 63) / 64) * 64);",
        f"int32_t nt_bmax = ({_UB_BUDGET_BYTES - 1024} - nt_aligned * {shared_bpe}) / (nt_aligned * {per_row_bpe});",
        "if (nt_bmax > 8) nt_bmax = 8;",
        "if (nt_bmax < 1) nt_bmax = 1;",
        "if (nt_bmax > (int32_t)(nt_r1 - nt_r0)) nt_bmax = (int32_t)(nt_r1 - nt_r0);",
        "int32_t nt_buf_total = nt_bmax * nt_aligned;",
        "TPipe nt_vpipe;",
        "TBuf<QuePosition::VECCALC> nt_vbuf;",
        f"nt_vpipe.InitBuffer(nt_vbuf, nt_buf_total * {per_row_bpe} + nt_aligned * {shared_bpe} + 1024);",
        "LocalTensor<uint8_t> nt_raw = nt_vbuf.Get<uint8_t>();",
        "int32_t nt_off = 0;",
    ]

    for var_name, c_type, bpe in io_specs:
        lines.append(
            f"LocalTensor<{c_type}> {var_name} = nt_raw[nt_off].ReinterpretCast<{c_type}>();"
        )

        if var_name in bc_names:
            lines.append(f"nt_off += nt_aligned * {bpe};")
        else:
            lines.append(f"nt_off += nt_buf_total * {bpe};")

    for s_idx in range(n_f32_slots):
        lines.append(
            f"LocalTensor<float> nt_f{s_idx} = nt_raw[nt_off].ReinterpretCast<float>();"
        )
        lines.append("nt_off += nt_buf_total * 4;")

    lines.append(
        "LocalTensor<float> nt_red_work = nt_raw[nt_off].ReinterpretCast<float>();"
    )
    lines.append("nt_off += nt_aligned * 4;")
    lines.append(
        "LocalTensor<float> nt_red_out = nt_raw[nt_off].ReinterpretCast<float>();"
    )

    for name in (*row_2d_inputs, *bcast_1d_inputs, *tensor_outputs):
        c_type = _SUPPORTED_DTYPES[_norm_dtype(context.tensors[name].dtype)][0]
        lines.append(f"GlobalTensor<{c_type}> nt_gt_{name};")
        lines.append(f"nt_gt_{name}.SetGlobalBuffer((__gm__ {c_type}*){gm[name]});")

    if bcast_1d_inputs:
        lines.append("SetFlag<HardEvent::S_MTE2>(0); WaitFlag<HardEvent::S_MTE2>(0);")

        for name in bcast_1d_inputs:
            c_type, bpe, _ = _SUPPORTED_DTYPES[_norm_dtype(context.tensors[name].dtype)]
            lines.extend(
                _emit_dma_in(
                    f"nt_io_{name}",
                    gm[name],
                    "0",
                    "nt_cols",
                    c_type,
                    bpe,
                    "",
                    f"rbc_{name}",
                    f"nt_gt_{name}",
                )
            )

        lines.append("SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);")

        for name in bcast_1d_inputs:
            dtype = _norm_dtype(context.tensors[name].dtype)

            if dtype != "float32":
                lines.append(
                    f"Cast(nt_bc_f_{name}, nt_io_{name}, RoundMode::CAST_NONE, nt_aligned);"
                )

        lines.append("PipeBarrier<PIPE_V>();")

    lines.append("for (int64_t nt_r = nt_r0; nt_r < nt_r1; nt_r += nt_bmax) {")
    lines.append(
        "    int32_t nt_nb = (int32_t)((nt_r1 - nt_r < nt_bmax) ? (nt_r1 - nt_r) : nt_bmax);"
    )
    lines.append("    int32_t nt_batch_cnt = nt_nb * nt_aligned;")
    lines.append("    SetFlag<HardEvent::S_MTE2>(0); WaitFlag<HardEvent::S_MTE2>(0);")
    lines.append("    for (int32_t nt_bi = 0; nt_bi < nt_nb; ++nt_bi) {")

    for name in row_2d_inputs:
        c_type, bpe, _ = _SUPPORTED_DTYPES[_norm_dtype(context.tensors[name].dtype)]
        lines.extend(
            _emit_dma_in(
                f"nt_io_{name}[nt_bi * nt_aligned]",
                gm[name],
                f"(nt_r + nt_bi) * ({row_strides[name]})",
                "nt_cols",
                c_type,
                bpe,
                "        ",
                f"br_{name}",
                f"nt_gt_{name}",
            )
        )

    lines.append("    }")
    lines.append("    SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);")

    for cl in compute_lines:
        lines.append("    " + cl)

    lines.append("    SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);")
    lines.append("    for (int32_t nt_bi = 0; nt_bi < nt_nb; ++nt_bi) {")

    for name in tensor_outputs:
        _, bpe, _ = _SUPPORTED_DTYPES[_norm_dtype(context.tensors[name].dtype)]
        lines.extend(
            _emit_dma_out(
                gm[name],
                f"(nt_r + nt_bi) * ({row_strides[name]})",
                f"nt_io_{name}[nt_bi * nt_aligned]",
                "nt_cols",
                bpe,
                "        ",
                f"br_{name}",
                f"nt_gt_{name}",
            )
        )

    lines.append("    }")
    lines.append("    SetFlag<HardEvent::MTE3_S>(0); WaitFlag<HardEvent::MTE3_S>(0);")
    lines.append("}")

    blocks_expr = (
        f"([&]() -> uint32_t {{ int64_t _m = ({m_expr}); "
        f"if (_m <= 0) return 1u; "
        f"int64_t _b = _m > {_MAX_AIV_CORES} ? {_MAX_AIV_CORES} : _m; "
        f"return (uint32_t)_b; }})()"
    )

    return AscendCVectorPlan(
        mode="2d_row_reduction_batched",
        guard=" && ".join(guard_terms),
        body="\n".join(lines),
        blocks_expr=blocks_expr,
        max_cores=_MAX_AIV_CORES,
        chunk_or_max_row=max_row,
    )
