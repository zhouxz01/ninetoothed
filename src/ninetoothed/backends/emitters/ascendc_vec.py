"""Multi-core vectorized AscendC UB pipeline lowering for NineToothed SSA IR.

Automatically lowers eligible contiguous 1D elementwise kernels, 2D elementwise
/ row-broadcast kernels, and 2D row-wise reduction + elementwise kernels to
multi-core (up to 48 AIV cores on Ascend 910B/dav-c220) bulk DataCopy/DataCopyPad
+ AscendC Vector Unit pipelines with:
  - 2-stage ping-pong double buffering (MTE2 / Vector / MTE3 overlap) on 1D ops
  - Column-tile-outer loop & smart core scaling on 2D elementwise / broadcast ops
  - Multi-row UB batching (up to 8 rows/iter) on 2D row reductions (Softmax/LayerNorm)
  - Fast 32B-aligned DataCopy with automatic DataCopyPad tail fallback
  - Sound runtime guard falling back to the exact scalar SSA path otherwise.
"""

from __future__ import annotations

from ninetoothed.backends.emitters._ascendc_vec_body import _lower_ssa_vector_body
from ninetoothed.backends.emitters._ascendc_vec_dma import (
    _MAX_AIV_CORES,
    _SUPPORTED_DTYPES,
    _SUPPORTED_OPCODES,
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
from ninetoothed.backends.emitters._ascendc_vec_plan2d import _try_plan_2d_row
from ninetoothed.backends.emitters.expressions import c_integer_expr


def plan_ascendc_vector(
    context,
    gm: dict[str, str],
) -> AscendCVectorPlan | None:
    """Try to build a multi-core vectorized AscendC UB plan for `context`."""
    program = context.kernel.ssa

    if program is None or len(program.blocks) != 1:
        return None

    operations = program.blocks[0].operations

    if not operations:
        return None

    for op in operations:
        if op.opcode not in _SUPPORTED_OPCODES:
            return None

        if getattr(op, "regions", ()):
            return None

    tensor_inputs = []
    scalar_inputs = []
    tensor_outputs = []

    for name in context.variables:
        info = context.tensors.get(name)

        if info is None:
            return None

        dtype = _norm_dtype(info.dtype)

        if info.ndim == 0:
            if dtype not in _SUPPORTED_DTYPES and dtype not in {"int32", "int64"}:
                return None

            scalar_inputs.append(name)
        else:
            if dtype not in _SUPPORTED_DTYPES:
                return None

            if (info.attrs or {}).get("jagged_dim") is not None:
                return None

            tensor_inputs.append(name)

    for name in context.outputs:
        info = context.tensors.get(name)

        if info is None or info.ndim == 0:
            return None

        dtype = _norm_dtype(info.dtype)

        if dtype not in _SUPPORTED_DTYPES:
            return None

        if (info.attrs or {}).get("jagged_dim") is not None:
            return None

        tensor_outputs.append(name)

    if not tensor_outputs:
        return None

    has_reduction = any(op.opcode.startswith("reduce.") for op in operations)

    if not has_reduction:
        plan_1d = _try_plan_1d_elementwise(
            context,
            operations,
            gm,
            tuple(tensor_inputs),
            tuple(scalar_inputs),
            tuple(tensor_outputs),
        )

        if plan_1d is not None:
            return plan_1d

    return _try_plan_2d_row(
        context,
        operations,
        gm,
        tuple(tensor_inputs),
        tuple(scalar_inputs),
        tuple(tensor_outputs),
    )


def _try_plan_1d_elementwise(
    context,
    operations,
    gm: dict[str, str],
    tensor_inputs: tuple[str, ...],
    scalar_inputs: tuple[str, ...],
    tensor_outputs: tuple[str, ...],
) -> AscendCVectorPlan | None:
    all_tensors = tuple(dict.fromkeys((*tensor_inputs, *tensor_outputs)))
    ref_shape = None
    ref_app = None
    extra_shape_guards = []

    for name in all_tensors:
        info = context.tensors[name]
        attrs = info.attrs or {}

        if attrs.get("source_ndim") != 1:
            return None

        if _tensor_layout_ops(info) != ("tile",):
            return None

        shape = _tensor_source_shape(info)
        app = _tensor_app_shape(info)

        if not shape or len(shape) != 1 or len(app) != 1:
            return None

        if ref_shape is None:
            ref_shape = shape[0]
            ref_app = app[0]
        else:
            if app[0] != ref_app:
                return None

            if shape[0] != ref_shape:
                extra_shape_guards.append(
                    f"(({c_integer_expr(shape[0])}) == ({c_integer_expr(ref_shape)}))"
                )

    if ref_shape is None:
        return None

    n_expr = c_integer_expr(ref_shape)
    guard_terms = [f"(({n_expr}) > 0)", *extra_shape_guards]
    elem_bytes = {}
    span_elems = {}
    same_domain = set()

    for name in all_tensors:
        info = context.tensors[name]
        dtype = _norm_dtype(info.dtype)
        elem_bytes[name] = _SUPPORTED_DTYPES[dtype][1]
        span_elems[name] = n_expr
        strides = _tensor_source_strides(info)

        if strides:
            s0 = c_integer_expr(strides[0])
            guard_terms.append(f"(({s0}) == 1)")

    for out in tensor_outputs:
        for inp in tensor_inputs:
            if elem_bytes[out] == elem_bytes[inp]:
                same_domain.add((out, inp))

    guard_terms.append(
        _safe_alias_guard(
            gm, tensor_inputs, tensor_outputs, elem_bytes, span_elems, same_domain
        )
    )

    lowered = _lower_ssa_vector_body(
        context,
        operations,
        tensor_inputs=tensor_inputs,
        broadcast_1d_inputs=(),
        scalar_inputs=scalar_inputs,
        tensor_outputs=tensor_outputs,
        cols_expr="nt_cur_cnt",
        app_cols_expr=c_integer_expr(ref_app),
        aligned_var="nt_aligned",
    )

    if lowered is None:
        return None

    n_f32_slots, io_specs, compute_lines = lowered
    io_bytes = sum(b for _, _, b in io_specs)
    work_bytes = n_f32_slots * 4
    # Double-buffer IO buffers (ping-pong) while sharing f32 compute slots!
    bytes_per_elem_db = io_bytes * 2 + work_bytes

    if bytes_per_elem_db <= 0:
        return None

    chunk = min(8192, ((_UB_BUDGET_BYTES - 512) // bytes_per_elem_db) // 64 * 64)

    if chunk < 64:
        return None

    lines = [
        "int64_t nt_bid = (int64_t)GetBlockIdx();",
        "int64_t nt_bnum = (int64_t)GetBlockNum();",
        f"int64_t nt_n = {n_expr};",
        "int64_t nt_total_g = (nt_n + 15) / 16;",
        "int64_t nt_per_core = (nt_total_g + nt_bnum - 1) / nt_bnum;",
        "int64_t nt_start = nt_bid * nt_per_core * 16;",
        "int64_t nt_end = nt_start + nt_per_core * 16;",
        "if (nt_end > nt_n) nt_end = nt_n;",
        "if (nt_start >= nt_end) return;",
        f"constexpr int32_t NT_CHUNK = {chunk};",
        "TPipe nt_vpipe;",
        "TBuf<QuePosition::VECCALC> nt_vbuf;",
        f"nt_vpipe.InitBuffer(nt_vbuf, NT_CHUNK * {bytes_per_elem_db} + 512);",
        "LocalTensor<uint8_t> nt_raw = nt_vbuf.Get<uint8_t>();",
        "int32_t nt_off = 0;",
    ]

    # Allocate ping-pong I/O buffers and shared f32 work buffers.
    for var_name, c_type, bpe in io_specs:
        lines.append(f"LocalTensor<{c_type}> {var_name}_db[2];")
        lines.append(f"{var_name}_db[0] = nt_raw[nt_off].ReinterpretCast<{c_type}>();")
        lines.append(f"nt_off += NT_CHUNK * {bpe};")
        lines.append(f"{var_name}_db[1] = nt_raw[nt_off].ReinterpretCast<{c_type}>();")
        lines.append(f"nt_off += NT_CHUNK * {bpe};")

    for s_idx in range(n_f32_slots):
        lines.append(
            f"LocalTensor<float> nt_f{s_idx} = nt_raw[nt_off].ReinterpretCast<float>();"
        )
        lines.append("nt_off += NT_CHUNK * 4;")

    for name in all_tensors:
        c_type = _SUPPORTED_DTYPES[_norm_dtype(context.tensors[name].dtype)][0]
        lines.append(f"GlobalTensor<{c_type}> nt_gt_{name};")
        lines.append(f"nt_gt_{name}.SetGlobalBuffer((__gm__ {c_type}*){gm[name]});")

    # Software-pipelined 2-stage ping-pong loop:
    # Overlaps MTE2(next) with Vector(cur) and MTE3(prev)!
    lines.extend(
        [
            "int64_t nt_nchunks = (nt_end - nt_start + NT_CHUNK - 1) / NT_CHUNK;",
            "SetFlag<HardEvent::MTE3_MTE2>(0);",
            "SetFlag<HardEvent::MTE3_MTE2>(1);",
            "SetFlag<HardEvent::V_MTE2>(0);",
            "SetFlag<HardEvent::V_MTE2>(1);",
            "for (int64_t nt_ci = 0; nt_ci < nt_nchunks; ++nt_ci) {",
            "    int32_t nt_p = (int32_t)(nt_ci & 1);",
            "    int64_t nt_pos = nt_start + nt_ci * NT_CHUNK;",
            "    int32_t nt_cur_cnt = (int32_t)((nt_end - nt_pos < NT_CHUNK) ? (nt_end - nt_pos) : NT_CHUNK);",
            "    int32_t nt_aligned = (nt_cur_cnt + 15) / 16 * 16;",
            "    WaitFlag<HardEvent::MTE3_MTE2>(nt_p);",
            "    WaitFlag<HardEvent::V_MTE2>(nt_p);",
        ]
    )

    for var_name, c_type, _ in io_specs:
        lines.append(f"    LocalTensor<{c_type}> {var_name} = {var_name}_db[nt_p];")

    for name in tensor_inputs:
        c_type, bpe, _ = _SUPPORTED_DTYPES[_norm_dtype(context.tensors[name].dtype)]
        lines.extend(
            _emit_dma_in(
                f"nt_io_{name}",
                gm[name],
                "nt_pos",
                "nt_cur_cnt",
                c_type,
                bpe,
                "    ",
                f"1d_{name}",
                f"nt_gt_{name}",
            )
        )

    lines.append("    SetFlag<HardEvent::MTE2_V>(nt_p);")
    lines.append("    WaitFlag<HardEvent::MTE2_V>(nt_p);")

    for cl in compute_lines:
        lines.append("    " + cl)

    lines.append("    SetFlag<HardEvent::V_MTE2>(nt_p);")
    lines.append("    SetFlag<HardEvent::V_MTE3>(nt_p);")
    lines.append("    WaitFlag<HardEvent::V_MTE3>(nt_p);")

    for name in tensor_outputs:
        _, bpe, _ = _SUPPORTED_DTYPES[_norm_dtype(context.tensors[name].dtype)]
        lines.extend(
            _emit_dma_out(
                gm[name],
                "nt_pos",
                f"nt_io_{name}",
                "nt_cur_cnt",
                bpe,
                "    ",
                f"1d_{name}",
                f"nt_gt_{name}",
            )
        )

    lines.append("    SetFlag<HardEvent::MTE3_MTE2>(nt_p);")
    lines.append("}")
    lines.append("WaitFlag<HardEvent::MTE3_MTE2>(0);")
    lines.append("WaitFlag<HardEvent::MTE3_MTE2>(1);")
    lines.append("WaitFlag<HardEvent::V_MTE2>(0);")
    lines.append("WaitFlag<HardEvent::V_MTE2>(1);")

    # Smart core scaling: avoid launching 48 cores on tiny Decode vectors!
    min_per_core = max(chunk, 4096)

    if n_expr.isdigit() and int(n_expr) <= min_per_core:
        blocks_expr = "1"
    else:
        blocks_expr = (
            f"([&]() -> uint32_t {{ int64_t _n = ({n_expr}); "
            f"if (_n <= 0) return 1u; "
            f"int64_t _b = (_n + {min_per_core - 1}) / {min_per_core}; "
            f"if (_b > {_MAX_AIV_CORES}) _b = {_MAX_AIV_CORES}; "
            f"return (uint32_t)(_b < 1 ? 1 : _b); }})()"
        )
    return AscendCVectorPlan(
        mode="1d_elementwise",
        guard=" && ".join(guard_terms),
        body="\n".join(lines),
        blocks_expr=blocks_expr,
        max_cores=_MAX_AIV_CORES,
        chunk_or_max_row=chunk,
    )
