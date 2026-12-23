"""SSA-to-AscendC Vector Unit instruction lowering for vectorized kernels."""

from __future__ import annotations

import math

from ninetoothed.backends.emitters._ascendc_vec_dma import (
    _SUPPORTED_DTYPES,
    _norm_dtype,
)


def _lower_ssa_vector_body(
    context,
    operations,
    *,
    tensor_inputs: tuple[str, ...],
    broadcast_1d_inputs: tuple[str, ...],
    scalar_inputs: tuple[str, ...],
    tensor_outputs: tuple[str, ...],
    cols_expr: str,
    app_cols_expr: str,
    aligned_var: str,
    is_row_reduction: bool = False,
    batched_rows: bool = False,
) -> tuple[int, list[tuple[str, str, int]], list[str]] | None:
    io_specs: list[tuple[str, str, int]] = []
    # The environment maps each SSA value to a `(kind, expr)` pair.
    # Kinds are `scalar` (uniform float), `rscalar` (per-row float array of length 8),
    # `vec` (batched or single `LocalTensor<float>`), `bvec` (1D broadcast
    # `LocalTensor<float>`), and `dtype` (dtype string).
    env: dict[str, tuple[str, str]] = {}
    vec_cnt = "nt_batch_cnt" if batched_rows else aligned_var

    last_use: dict[str, int] = {}

    for idx, op in enumerate(operations):
        for operand in op.operands:
            last_use[operand] = idx

    free_slots: list[int] = []
    next_slot = 0
    slot_last_use: dict[int, int] = {}
    expr_to_slot: dict[str, int] = {}

    def bind_slot_use(vec_expr: str, val_name: str | None):
        if val_name is not None and vec_expr in expr_to_slot:
            sid = expr_to_slot[vec_expr]
            lu = last_use.get(val_name, -1)

            if lu > slot_last_use.get(sid, -1):
                slot_last_use[sid] = lu

    def alloc_slot(val_name: str | None = None) -> tuple[int, str]:
        nonlocal next_slot

        if free_slots:
            sid = free_slots.pop()
        else:
            sid = next_slot
            next_slot += 1

        expr = f"nt_f{sid}"
        expr_to_slot[expr] = sid

        if val_name is not None:
            slot_last_use[sid] = last_use.get(val_name, -1)
        return sid, expr

    def release_dead(step_idx: int):
        dead = [sid for sid, lu in list(slot_last_use.items()) if lu <= step_idx]

        for sid in dead:
            del slot_last_use[sid]
            free_slots.append(sid)

    lines: list[str] = []

    all_io = tuple(
        dict.fromkeys((*tensor_inputs, *broadcast_1d_inputs, *tensor_outputs))
    )

    for name in all_io:
        dtype = _norm_dtype(context.tensors[name].dtype)
        c_type, bpe, _ = _SUPPORTED_DTYPES[dtype]
        io_specs.append((f"nt_io_{name}", c_type, bpe))

        if name in broadcast_1d_inputs and dtype != "float32":
            io_specs.append((f"nt_bc_f_{name}", "float", 4))

    store_consumed = {op.operands[0] for op in operations if op.opcode == "mem.store"}
    use_counts: dict[str, int] = {}

    for op in operations:
        for operand in op.operands:
            use_counts[operand] = use_counts.get(operand, 0) + 1

    need_bf16_round = False
    need_fp16_round = False

    for op in operations:
        if not op.results or op.opcode in (
            "arith.constant",
            "dtype.constant",
            "dtype.of",
            "shape.dim",
        ):
            continue

        r = op.results[0]
        rdt = _norm_dtype(r.type.dtype)

        if rdt in ("bfloat16", "float16") and not (
            r.name in store_consumed and use_counts.get(r.name, 0) == 1
        ):
            if rdt == "bfloat16":
                need_bf16_round = True
            else:
                need_fp16_round = True

    if need_bf16_round:
        io_specs.append(("nt_rnd_bf16", "bfloat16_t", 2))

    if need_fp16_round:
        io_specs.append(("nt_rnd_fp16", "half", 2))

    def maybe_round_result(op_obj, vec_dst: str):
        if not op_obj.results:
            return

        r = op_obj.results[0]
        rdt = _norm_dtype(r.type.dtype)

        if rdt in ("bfloat16", "float16") and not (
            r.name in store_consumed and use_counts.get(r.name, 0) == 1
        ):
            tmp = "nt_rnd_bf16" if rdt == "bfloat16" else "nt_rnd_fp16"
            lines.append(
                f"Cast({tmp}, {vec_dst}, RoundMode::CAST_RINT, {vec_cnt}); PipeBarrier<PIPE_V>();"
            )
            lines.append(
                f"Cast({vec_dst}, {tmp}, RoundMode::CAST_NONE, {vec_cnt}); PipeBarrier<PIPE_V>();"
            )

    for name in scalar_inputs:
        env[name] = ("scalar", f"(float)({name})")

    for name in broadcast_1d_inputs:
        dtype = _norm_dtype(context.tensors[name].dtype)
        bkind = "bvec" if batched_rows else "vec"

        if dtype == "float32":
            env[name] = (bkind, f"nt_io_{name}")
        else:
            env[name] = (bkind, f"nt_bc_f_{name}")

    cast_emitted = False

    for name in tensor_inputs:
        dtype = _norm_dtype(context.tensors[name].dtype)

        if dtype == "float32":
            env[name] = ("vec", f"nt_io_{name}")
        else:
            _, buf = alloc_slot(name)
            lines.append(f"Cast({buf}, nt_io_{name}, RoundMode::CAST_NONE, {vec_cnt});")
            env[name] = ("vec", buf)
            cast_emitted = True

    if cast_emitted:
        lines.append("PipeBarrier<PIPE_V>();")

    def get_entry(name: str) -> tuple[str | None, str | None]:
        e = env.get(name)

        return (e[0], e[1]) if e else (None, None)

    def emit_scalar_bin(op_code: str, a: str, b: str) -> str | None:
        if op_code == "arith.add":
            return f"(({a}) + ({b}))"

        if op_code == "arith.sub":
            return f"(({a}) - ({b}))"

        if op_code == "arith.mul":
            return f"(({a}) * ({b}))"

        if op_code in ("arith.div", "arith.truediv"):
            return f"(({a}) / ({b}))"

        if op_code == "math.maximum":
            return f"((({a}) > ({b})) ? ({a}) : ({b}))"

        if op_code == "math.minimum":
            return f"((({a}) < ({b})) ? ({a}) : ({b}))"
        return None

    def emit_vec_vs_scalar(
        code: str,
        dst: str,
        v_expr: str,
        s_expr: str,
        cnt: str,
        flip: bool,
        indent: str = "",
    ):
        if not flip:
            if code == "arith.add":
                lines.append(f"{indent}Adds({dst}, {v_expr}, ({s_expr}), {cnt});")
            elif code == "arith.sub":
                lines.append(f"{indent}Adds({dst}, {v_expr}, -({s_expr}), {cnt});")
            elif code == "arith.mul":
                lines.append(f"{indent}Muls({dst}, {v_expr}, ({s_expr}), {cnt});")
            elif code in ("arith.div", "arith.truediv"):
                lines.append(
                    f"{indent}Muls({dst}, {v_expr}, 1.0f / ({s_expr}), {cnt});"
                )
            elif code == "math.maximum":
                lines.append(f"{indent}Maxs({dst}, {v_expr}, ({s_expr}), {cnt});")
            elif code == "math.minimum":
                lines.append(f"{indent}Mins({dst}, {v_expr}, ({s_expr}), {cnt});")
        else:
            if code == "arith.add":
                lines.append(f"{indent}Adds({dst}, {v_expr}, ({s_expr}), {cnt});")
            elif code == "arith.mul":
                lines.append(f"{indent}Muls({dst}, {v_expr}, ({s_expr}), {cnt});")
            elif code == "arith.sub":
                lines.append(
                    f"{indent}Muls({dst}, {v_expr}, -1.0f, {cnt}); PipeBarrier<PIPE_V>();"
                )
                lines.append(f"{indent}Adds({dst}, {dst}, ({s_expr}), {cnt});")
            elif code in ("arith.div", "arith.truediv"):
                lines.append(
                    f"{indent}Reciprocal({dst}, {v_expr}, {cnt}); PipeBarrier<PIPE_V>();"
                )
                lines.append(f"{indent}Muls({dst}, {dst}, ({s_expr}), {cnt});")
            elif code == "math.maximum":
                lines.append(f"{indent}Maxs({dst}, {v_expr}, ({s_expr}), {cnt});")
            elif code == "math.minimum":
                lines.append(f"{indent}Mins({dst}, {v_expr}, ({s_expr}), {cnt});")

    for idx, op in enumerate(operations):
        code = op.opcode
        attrs = getattr(op, "attrs", {}) or {}
        res_name = op.results[0].name if op.results else None

        if code == "arith.constant":
            val = attrs.get("value")

            if isinstance(val, (int, float)) and not isinstance(val, bool):
                fval = float(val)

                if math.isfinite(fval):
                    env[res_name] = ("scalar", f"{fval:.9e}f")
                elif math.isinf(fval):
                    env[res_name] = (
                        "scalar",
                        "(-__builtin_inff())" if fval < 0 else "__builtin_inff()",
                    )
                else:
                    return None
            else:
                return None

        elif code == "dtype.constant":
            env[res_name] = ("dtype", _norm_dtype(str(attrs.get("value", ""))))

        elif code == "dtype.of":
            src = op.operands[0]
            tinfo = context.tensors.get(src)

            if tinfo is None:
                return None

            env[res_name] = ("dtype", _norm_dtype(tinfo.dtype))

        elif code == "shape.dim":
            dim = attrs.get("dim")
            src_flag = attrs.get("source", False)

            if is_row_reduction and dim in (1, -1):
                env[res_name] = (
                    "scalar",
                    f"(float)({cols_expr if src_flag else app_cols_expr})",
                )
            else:
                return None

        elif code == "tensor.cast":
            src = op.operands[0]

            if src not in env:
                return None

            src_kind, src_expr = env[src]
            rdt = _norm_dtype(op.results[0].type.dtype) if op.results else ""

            if rdt not in ("float32", "float16", "bfloat16"):
                return None

            if (
                src_kind == "vec"
                and rdt in ("bfloat16", "float16")
                and not (
                    res_name in store_consumed and use_counts.get(res_name, 0) == 1
                )
            ):
                _, dst = alloc_slot(res_name)
                tmp = "nt_rnd_bf16" if rdt == "bfloat16" else "nt_rnd_fp16"
                lines.append(
                    f"Cast({tmp}, {src_expr}, RoundMode::CAST_RINT, {vec_cnt}); PipeBarrier<PIPE_V>();"
                )
                lines.append(
                    f"Cast({dst}, {tmp}, RoundMode::CAST_NONE, {vec_cnt}); PipeBarrier<PIPE_V>();"
                )
                env[res_name] = ("vec", dst)
            else:
                env[res_name] = env[src]

                if src_kind == "vec":
                    bind_slot_use(src_expr, res_name)

        elif code in (
            "arith.add",
            "arith.sub",
            "arith.mul",
            "arith.div",
            "arith.truediv",
            "math.maximum",
            "math.minimum",
        ):
            a_name, b_name = op.operands[0], op.operands[1]
            ka, ea = get_entry(a_name)
            kb, eb = get_entry(b_name)

            if ka is None or kb is None:
                return None

            fn_map = {
                "arith.add": "Add",
                "arith.sub": "Sub",
                "arith.mul": "Mul",
                "arith.div": "Div",
                "arith.truediv": "Div",
                "math.maximum": "Max",
                "math.minimum": "Min",
            }

            if ka == "scalar" and kb == "scalar":
                expr = emit_scalar_bin(code, ea, eb)

                if expr is None:
                    return None

                env[res_name] = ("scalar", expr)
            elif ka in ("scalar", "rscalar") and kb in ("scalar", "rscalar"):
                arr = f"nt_rs_{idx}"
                lines.append(f"float {arr}[8];")
                a_elem = f"{ea}[nt_bi]" if ka == "rscalar" else ea
                b_elem = f"{eb}[nt_bi]" if kb == "rscalar" else eb
                expr = emit_scalar_bin(code, a_elem, b_elem)

                if expr is None:
                    return None

                lines.append(
                    f"for (int32_t nt_bi = 0; nt_bi < nt_nb; ++nt_bi) {{ {arr}[nt_bi] = {expr}; }}"
                )
                env[res_name] = ("rscalar", arr)
            elif ka == "vec" and kb == "vec":
                _, dst = alloc_slot(res_name)
                lines.append(f"{fn_map[code]}({dst}, {ea}, {eb}, {vec_cnt});")
                lines.append("PipeBarrier<PIPE_V>();")
                maybe_round_result(op, dst)
                env[res_name] = ("vec", dst)
            elif (ka == "vec" and kb == "bvec") or (ka == "bvec" and kb == "vec"):
                _, dst = alloc_slot(res_name)
                lines.append("for (int32_t nt_bi = 0; nt_bi < nt_nb; ++nt_bi) {")

                if ka == "vec":
                    lines.append(
                        f"    {fn_map[code]}({dst}[nt_bi * {aligned_var}], {ea}[nt_bi * {aligned_var}], {eb}, {aligned_var});"
                    )
                else:
                    lines.append(
                        f"    {fn_map[code]}({dst}[nt_bi * {aligned_var}], {ea}, {eb}[nt_bi * {aligned_var}], {aligned_var});"
                    )

                lines.append("}")
                lines.append("PipeBarrier<PIPE_V>();")
                maybe_round_result(op, dst)
                env[res_name] = ("vec", dst)
            elif ka == "vec" and kb == "scalar":
                _, dst = alloc_slot(res_name)
                emit_vec_vs_scalar(code, dst, ea, eb, vec_cnt, flip=False)
                lines.append("PipeBarrier<PIPE_V>();")
                maybe_round_result(op, dst)
                env[res_name] = ("vec", dst)
            elif ka == "scalar" and kb == "vec":
                _, dst = alloc_slot(res_name)
                emit_vec_vs_scalar(code, dst, eb, ea, vec_cnt, flip=True)
                lines.append("PipeBarrier<PIPE_V>();")
                maybe_round_result(op, dst)
                env[res_name] = ("vec", dst)
            elif ka == "vec" and kb == "rscalar":
                _, dst = alloc_slot(res_name)
                lines.append("for (int32_t nt_bi = 0; nt_bi < nt_nb; ++nt_bi) {")
                emit_vec_vs_scalar(
                    code,
                    f"{dst}[nt_bi * {aligned_var}]",
                    f"{ea}[nt_bi * {aligned_var}]",
                    f"{eb}[nt_bi]",
                    aligned_var,
                    flip=False,
                    indent="    ",
                )
                lines.append("}")
                lines.append("PipeBarrier<PIPE_V>();")
                maybe_round_result(op, dst)
                env[res_name] = ("vec", dst)
            elif ka == "rscalar" and kb == "vec":
                _, dst = alloc_slot(res_name)
                lines.append("for (int32_t nt_bi = 0; nt_bi < nt_nb; ++nt_bi) {")
                emit_vec_vs_scalar(
                    code,
                    f"{dst}[nt_bi * {aligned_var}]",
                    f"{eb}[nt_bi * {aligned_var}]",
                    f"{ea}[nt_bi]",
                    aligned_var,
                    flip=True,
                    indent="    ",
                )
                lines.append("}")
                lines.append("PipeBarrier<PIPE_V>();")
                maybe_round_result(op, dst)
                env[res_name] = ("vec", dst)
            else:
                return None

        elif code == "arith.neg":
            src = op.operands[0]
            ks, es = get_entry(src)

            if ks == "scalar":
                env[res_name] = ("scalar", f"(-({es}))")
            elif ks == "rscalar":
                arr = f"nt_rs_{idx}"
                lines.append(
                    f"float {arr}[8]; for (int32_t nt_bi = 0; nt_bi < nt_nb; ++nt_bi) {{ {arr}[nt_bi] = -({es}[nt_bi]); }}"
                )
                env[res_name] = ("rscalar", arr)
            elif ks == "vec":
                _, dst = alloc_slot(res_name)
                lines.append(f"Muls({dst}, {es}, -1.0f, {vec_cnt});")
                lines.append("PipeBarrier<PIPE_V>();")
                env[res_name] = ("vec", dst)
            else:
                return None

        elif code in (
            "math.exp",
            "math.log",
            "math.sqrt",
            "math.rsqrt",
            "math.abs",
            "call.exp",
            "call.log",
            "call.sqrt",
            "call.rsqrt",
            "call.abs",
        ):
            mcode = "math." + code.split(".", 1)[1]
            src = op.operands[0]
            ks, es = get_entry(src)

            if ks == "scalar":
                s_map = {
                    "math.exp": f"exp({es})",
                    "math.log": f"log({es})",
                    "math.sqrt": f"sqrt({es})",
                    "math.rsqrt": f"(1.0f / sqrt({es}))",
                    "math.abs": f"((({es}) < 0.0f) ? -({es}) : ({es}))",
                }
                env[res_name] = ("scalar", s_map[mcode])
            elif ks == "rscalar":
                arr = f"nt_rs_{idx}"
                lines.append(f"float {arr}[8];")
                el = f"{es}[nt_bi]"
                s_map = {
                    "math.exp": f"exp({el})",
                    "math.log": f"log({el})",
                    "math.sqrt": f"sqrt({el})",
                    "math.rsqrt": f"(1.0f / sqrt({el}))",
                    "math.abs": f"((({el}) < 0.0f) ? -({el}) : ({el}))",
                }
                lines.append(
                    f"for (int32_t nt_bi = 0; nt_bi < nt_nb; ++nt_bi) {{ {arr}[nt_bi] = {s_map[mcode]}; }}"
                )
                env[res_name] = ("rscalar", arr)
            elif ks == "vec":
                _, dst = alloc_slot(res_name)
                v_map = {
                    "math.exp": "Exp",
                    "math.log": "Ln",
                    "math.sqrt": "Sqrt",
                    "math.rsqrt": "Rsqrt",
                    "math.abs": "Abs",
                }
                lines.append(f"{v_map[mcode]}({dst}, {es}, {vec_cnt});")
                lines.append("PipeBarrier<PIPE_V>();")
                env[res_name] = ("vec", dst)
            else:
                return None

        elif code in ("math.tanh", "call.tanh"):
            src = op.operands[0]
            ks, vv = get_entry(src)

            if ks != "vec":
                return None

            _, dst = alloc_slot(res_name)
            lines.append(f"Muls({dst}, {vv}, 2.0f, {vec_cnt}); PipeBarrier<PIPE_V>();")
            lines.append(
                f"Mins({dst}, {dst}, 20.0f, {vec_cnt}); PipeBarrier<PIPE_V>();"
            )
            lines.append(
                f"Maxs({dst}, {dst}, -20.0f, {vec_cnt}); PipeBarrier<PIPE_V>();"
            )
            lines.append(f"Exp({dst}, {dst}, {vec_cnt}); PipeBarrier<PIPE_V>();")
            lines.append(f"Adds({dst}, {dst}, 1.0f, {vec_cnt}); PipeBarrier<PIPE_V>();")
            lines.append(f"Reciprocal({dst}, {dst}, {vec_cnt}); PipeBarrier<PIPE_V>();")
            lines.append(
                f"Muls({dst}, {dst}, -2.0f, {vec_cnt}); PipeBarrier<PIPE_V>();"
            )
            lines.append(f"Adds({dst}, {dst}, 1.0f, {vec_cnt}); PipeBarrier<PIPE_V>();")
            env[res_name] = ("vec", dst)

        elif code in ("math.sigmoid", "call.sigmoid"):
            src = op.operands[0]
            ks, vv = get_entry(src)

            if ks != "vec":
                return None

            _, dst = alloc_slot(res_name)
            lines.append(f"Muls({dst}, {vv}, -1.0f, {vec_cnt}); PipeBarrier<PIPE_V>();")
            lines.append(
                f"Mins({dst}, {dst}, 20.0f, {vec_cnt}); PipeBarrier<PIPE_V>();"
            )
            lines.append(
                f"Maxs({dst}, {dst}, -20.0f, {vec_cnt}); PipeBarrier<PIPE_V>();"
            )
            lines.append(f"Exp({dst}, {dst}, {vec_cnt}); PipeBarrier<PIPE_V>();")
            lines.append(f"Adds({dst}, {dst}, 1.0f, {vec_cnt}); PipeBarrier<PIPE_V>();")
            lines.append(f"Reciprocal({dst}, {dst}, {vec_cnt}); PipeBarrier<PIPE_V>();")
            env[res_name] = ("vec", dst)

        elif code in ("math.erf", "call.erf"):
            src = op.operands[0]
            ks, vv = get_entry(src)

            if ks != "vec":
                return None

            _, dst = alloc_slot(res_name)
            low_prec = bool(tensor_outputs) and all(
                _norm_dtype(context.tensors[o].dtype) in ("bfloat16", "float16")
                for o in tensor_outputs
            )

            if low_prec:
                # Fast rational-tanh erf: erf(u) ~= tanh(2/sqrt(pi) * u * (1 + 0.08943*u^2))
                # Max error < 3.5e-4 across R (< 0.1 ULP of BF16), 11 vector ops & 1 temp slot.
                t_id, t_buf = alloc_slot()
                lines.append(
                    f"Mul({t_buf}, {vv}, {vv}, {vec_cnt}); PipeBarrier<PIPE_V>();"
                )
                lines.append(
                    f"Muls({t_buf}, {t_buf}, 0.089430f, {vec_cnt}); PipeBarrier<PIPE_V>();"
                )
                lines.append(
                    f"Adds({t_buf}, {t_buf}, 1.0f, {vec_cnt}); PipeBarrier<PIPE_V>();"
                )
                lines.append(
                    f"Mul({t_buf}, {t_buf}, {vv}, {vec_cnt}); PipeBarrier<PIPE_V>();"
                )
                lines.append(
                    f"Muls({t_buf}, {t_buf}, -2.256758334f, {vec_cnt}); PipeBarrier<PIPE_V>();"
                )
                lines.append(
                    f"Mins({t_buf}, {t_buf}, 80.0f, {vec_cnt}); PipeBarrier<PIPE_V>();"
                )
                lines.append(
                    f"Maxs({t_buf}, {t_buf}, -80.0f, {vec_cnt}); PipeBarrier<PIPE_V>();"
                )
                lines.append(
                    f"Exp({t_buf}, {t_buf}, {vec_cnt}); PipeBarrier<PIPE_V>();"
                )
                lines.append(
                    f"Adds({t_buf}, {t_buf}, 1.0f, {vec_cnt}); PipeBarrier<PIPE_V>();"
                )
                lines.append(
                    f"Reciprocal({dst}, {t_buf}, {vec_cnt}); PipeBarrier<PIPE_V>();"
                )
                lines.append(
                    f"Muls({dst}, {dst}, 2.0f, {vec_cnt}); PipeBarrier<PIPE_V>();"
                )
                lines.append(
                    f"Adds({dst}, {dst}, -1.0f, {vec_cnt}); PipeBarrier<PIPE_V>();"
                )
                free_slots.append(t_id)
                env[res_name] = ("vec", dst)
                continue

            t_id, t_buf = alloc_slot()
            a_id, a_buf = alloc_slot()
            p_id, p_buf = alloc_slot()
            lines.append(f"Abs({a_buf}, {vv}, {vec_cnt}); PipeBarrier<PIPE_V>();")
            lines.append(
                f"Muls({t_buf}, {a_buf}, 0.3275911f, {vec_cnt}); PipeBarrier<PIPE_V>();"
            )
            lines.append(
                f"Adds({t_buf}, {t_buf}, 1.0f, {vec_cnt}); PipeBarrier<PIPE_V>();"
            )
            lines.append(
                f"Reciprocal({t_buf}, {t_buf}, {vec_cnt}); PipeBarrier<PIPE_V>();"
            )
            lines.append(
                f"Muls({p_buf}, {t_buf}, 1.061405429f, {vec_cnt}); PipeBarrier<PIPE_V>();"
            )
            lines.append(
                f"Adds({p_buf}, {p_buf}, -1.453152027f, {vec_cnt}); PipeBarrier<PIPE_V>();"
            )
            lines.append(
                f"Mul({p_buf}, {p_buf}, {t_buf}, {vec_cnt}); PipeBarrier<PIPE_V>();"
            )
            lines.append(
                f"Adds({p_buf}, {p_buf}, 1.421413741f, {vec_cnt}); PipeBarrier<PIPE_V>();"
            )
            lines.append(
                f"Mul({p_buf}, {p_buf}, {t_buf}, {vec_cnt}); PipeBarrier<PIPE_V>();"
            )
            lines.append(
                f"Adds({p_buf}, {p_buf}, -0.284496736f, {vec_cnt}); PipeBarrier<PIPE_V>();"
            )
            lines.append(
                f"Mul({p_buf}, {p_buf}, {t_buf}, {vec_cnt}); PipeBarrier<PIPE_V>();"
            )
            lines.append(
                f"Adds({p_buf}, {p_buf}, 0.254829592f, {vec_cnt}); PipeBarrier<PIPE_V>();"
            )
            lines.append(
                f"Mul({p_buf}, {p_buf}, {t_buf}, {vec_cnt}); PipeBarrier<PIPE_V>();"
            )
            lines.append(
                f"Mul({t_buf}, {a_buf}, {a_buf}, {vec_cnt}); PipeBarrier<PIPE_V>();"
            )
            lines.append(
                f"Muls({t_buf}, {t_buf}, -1.0f, {vec_cnt}); PipeBarrier<PIPE_V>();"
            )
            lines.append(
                f"Maxs({t_buf}, {t_buf}, -80.0f, {vec_cnt}); PipeBarrier<PIPE_V>();"
            )
            lines.append(f"Exp({t_buf}, {t_buf}, {vec_cnt}); PipeBarrier<PIPE_V>();")
            lines.append(
                f"Mul({dst}, {p_buf}, {t_buf}, {vec_cnt}); PipeBarrier<PIPE_V>();"
            )
            lines.append(
                f"Muls({dst}, {dst}, -1.0f, {vec_cnt}); PipeBarrier<PIPE_V>();"
            )
            lines.append(f"Adds({dst}, {dst}, 1.0f, {vec_cnt}); PipeBarrier<PIPE_V>();")
            lines.append(
                f"Adds({a_buf}, {a_buf}, 1e-30f, {vec_cnt}); PipeBarrier<PIPE_V>();"
            )
            lines.append(
                f"Reciprocal({t_buf}, {a_buf}, {vec_cnt}); PipeBarrier<PIPE_V>();"
            )
            lines.append(
                f"Mul({t_buf}, {vv}, {t_buf}, {vec_cnt}); PipeBarrier<PIPE_V>();"
            )
            lines.append(
                f"Mul({dst}, {dst}, {t_buf}, {vec_cnt}); PipeBarrier<PIPE_V>();"
            )
            free_slots.extend((t_id, a_id, p_id))
            env[res_name] = ("vec", dst)

        elif code in ("reduce.sum", "reduce.max", "reduce.min"):
            if not is_row_reduction or attrs.get("axis") not in (1, -1, None):
                return None

            src = op.operands[0]
            ks, vv = get_entry(src)

            if ks != "vec":
                return None

            s_var = f"nt_rs_{idx}"

            if batched_rows:
                lines.append(f"float {s_var}[8];")
                lines.append("for (int32_t nt_bi = 0; nt_bi < nt_nb; ++nt_bi) {")

                if code == "reduce.sum":
                    lines.append(
                        f"    ReduceSum<float>(nt_red_out[nt_bi * 8], {vv}[nt_bi * {aligned_var}], nt_red_work, (int32_t){cols_expr});"
                    )
                elif code == "reduce.max":
                    lines.append(
                        f"    ReduceMax<float>(nt_red_out[nt_bi * 8], {vv}[nt_bi * {aligned_var}], nt_red_work, (int32_t){cols_expr}, false);"
                    )
                else:
                    lines.append(
                        f"    ReduceMin<float>(nt_red_out[nt_bi * 8], {vv}[nt_bi * {aligned_var}], nt_red_work, (int32_t){cols_expr}, false);"
                    )

                lines.append("    PipeBarrier<PIPE_V>();")
                lines.append("}")
                lines.append("SetFlag<HardEvent::V_S>(0); WaitFlag<HardEvent::V_S>(0);")
                lines.append(
                    f"for (int32_t nt_bi = 0; nt_bi < nt_nb; ++nt_bi) {{ {s_var}[nt_bi] = nt_red_out.GetValue(nt_bi * 8); }}"
                )
                lines.append("SetFlag<HardEvent::S_V>(0); WaitFlag<HardEvent::S_V>(0);")
                env[res_name] = ("rscalar", s_var)
            else:
                if code == "reduce.sum":
                    lines.append(
                        f"ReduceSum<float>(nt_red_out, {vv}, nt_red_work, (int32_t){cols_expr});"
                    )
                elif code == "reduce.max":
                    lines.append(
                        f"ReduceMax<float>(nt_red_out, {vv}, nt_red_work, (int32_t){cols_expr}, false);"
                    )
                else:
                    lines.append(
                        f"ReduceMin<float>(nt_red_out, {vv}, nt_red_work, (int32_t){cols_expr}, false);"
                    )

                lines.append("SetFlag<HardEvent::V_S>(0); WaitFlag<HardEvent::V_S>(0);")
                lines.append(f"float {s_var} = nt_red_out.GetValue(0);")
                lines.append("SetFlag<HardEvent::S_V>(0); WaitFlag<HardEvent::S_V>(0);")
                env[res_name] = ("scalar", s_var)

        elif code == "mem.store":
            val_name = op.operands[0]
            target_name = attrs.get("target") or (
                op.operands[1] if len(op.operands) > 1 else None
            )

            if target_name not in tensor_outputs:
                return None

            kv, ev = get_entry(val_name)
            out_dtype = _norm_dtype(context.tensors[target_name].dtype)

            if kv == "vec":
                if out_dtype == "float32":
                    lines.append(f"Adds(nt_io_{target_name}, {ev}, 0.0f, {vec_cnt});")
                else:
                    lines.append(
                        f"Cast(nt_io_{target_name}, {ev}, RoundMode::CAST_RINT, {vec_cnt});"
                    )

                lines.append("PipeBarrier<PIPE_V>();")
            elif kv == "scalar":
                if out_dtype == "float32":
                    lines.append(
                        f"Duplicate(nt_io_{target_name}, (float)({ev}), {vec_cnt});"
                    )
                else:
                    t_id, t_buf = alloc_slot()
                    lines.append(
                        f"Duplicate({t_buf}, (float)({ev}), {vec_cnt}); PipeBarrier<PIPE_V>();"
                    )
                    lines.append(
                        f"Cast(nt_io_{target_name}, {t_buf}, RoundMode::CAST_RINT, {vec_cnt});"
                    )
                    free_slots.append(t_id)

                lines.append("PipeBarrier<PIPE_V>();")
            else:
                return None
        else:
            return None

        release_dead(idx)

    return next_slot, io_specs, lines
