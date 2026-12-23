"""Shared constants, tensor metadata helpers, and DMA emitters for AscendC vector lowering."""

from __future__ import annotations

from dataclasses import dataclass

from ninetoothed.backends.emitters import ssa as common

_MAX_AIV_CORES = 48
_UB_BUDGET_BYTES = 160 * 1024  # Conservative budget inside the 192 KB UB.

_SUPPORTED_DTYPES = {
    "float32": ("float", 4, 8),
    "float16": ("half", 2, 16),
    "bfloat16": ("bfloat16_t", 2, 16),
}

_SUPPORTED_OPCODES = frozenset(
    {
        "arith.constant",
        "arith.add",
        "arith.sub",
        "arith.mul",
        "arith.div",
        "arith.truediv",
        "arith.neg",
        "dtype.constant",
        "dtype.of",
        "shape.dim",
        "tensor.cast",
        "math.exp",
        "math.log",
        "math.sqrt",
        "math.rsqrt",
        "math.abs",
        "math.maximum",
        "math.minimum",
        "math.tanh",
        "math.sigmoid",
        "math.erf",
        "call.exp",
        "call.log",
        "call.sqrt",
        "call.rsqrt",
        "call.abs",
        "call.tanh",
        "call.sigmoid",
        "call.erf",
        "reduce.sum",
        "reduce.max",
        "reduce.min",
        "mem.store",
    }
)


@dataclass(frozen=True)
class AscendCVectorPlan:
    mode: str
    guard: str
    body: str
    blocks_expr: str
    max_cores: int
    chunk_or_max_row: int


def _norm_dtype(dtype: str | None) -> str:
    return common.normalize_dtype(dtype) if dtype else ""


def _tensor_source_shape(info) -> tuple[str, ...] | None:
    attrs = info.attrs or {}
    shape = attrs.get("source_shape") or info.source_shape or info.shape

    if not shape:
        return None
    return tuple(str(s) for s in shape)


def _tensor_source_strides(info) -> tuple[str, ...]:
    attrs = info.attrs or {}
    strides = info.source_strides or attrs.get("source_strides") or ()

    return tuple(str(s) for s in strides)


def _tensor_app_shape(info) -> tuple[str, ...]:
    attrs = info.attrs or {}
    shape = attrs.get("application_shape") or ()

    return tuple(str(s) for s in shape)


def _tensor_layout_ops(info) -> tuple[str, ...]:
    attrs = info.attrs or {}

    return tuple(attrs.get("layout_operations") or ())


def _safe_alias_guard(
    gm: dict[str, str],
    inputs: tuple[str, ...],
    outputs: tuple[str, ...],
    elem_bytes: dict[str, int],
    span_elems: dict[str, str],
    same_domain_allow_inplace: dict[tuple[str, str], str] | set[tuple[str, str]],
) -> str:
    terms = []

    for i, out in enumerate(outputs):
        out_ptr = f"(uintptr_t){gm[out]}"
        out_sz = f"((uintptr_t)({span_elems[out]}) * {elem_bytes[out]}ULL)"

        for other in (*inputs, *outputs[i + 1 :]):
            if other not in gm:
                continue

            oth_ptr = f"(uintptr_t){gm[other]}"
            oth_sz = f"((uintptr_t)({span_elems[other]}) * {elem_bytes[other]}ULL)"
            disjoint = (
                f"(({out_ptr} >= {oth_ptr} && ({out_ptr} - {oth_ptr}) >= {oth_sz}) || "
                f"({oth_ptr} >= {out_ptr} && ({oth_ptr} - {out_ptr}) >= {out_sz}))"
            )

            if (
                isinstance(same_domain_allow_inplace, dict)
                and (out, other) in same_domain_allow_inplace
            ):
                extra = same_domain_allow_inplace[(out, other)]

                if extra:
                    terms.append(
                        f"((({out_ptr} == {oth_ptr}) && ({extra})) || {disjoint})"
                    )
                else:
                    terms.append(f"(({out_ptr} == {oth_ptr}) || {disjoint})")
            elif (out, other) in same_domain_allow_inplace:
                terms.append(f"(({out_ptr} == {oth_ptr}) || {disjoint})")
            else:
                terms.append(disjoint)
    return " && ".join(terms) if terms else "true"


def _dma_aligned(base: str, offset: str, count: str, itemsize: int) -> str:
    # AscendC DataCopy requires 32-byte GM addresses and lengths.
    mask = 32 // itemsize - 1

    return (
        f"((((uintptr_t){base}) & 31) == 0) && "
        f"((({offset}) & {mask}) == 0) && ((({count}) & {mask}) == 0)"
    )


def _emit_dma_in(
    dst_expr: str,
    gm_base: str,
    gm_off_expr: str,
    cnt_expr: str,
    c_type: str,
    bpe: int,
    indent: str,
    uid: str,
    gt_name: str,
) -> list[str]:
    """Use fast DataCopy when GM addr & count are 32B-aligned, else DataCopyPad."""
    aligned = _dma_aligned(gm_base, gm_off_expr, cnt_expr, bpe)

    return [
        f"{indent}if ({aligned}) {{",
        f"{indent}    DataCopy({dst_expr}, {gt_name}[{gm_off_expr}], (uint32_t)({cnt_expr}));",
        f"{indent}}} else {{",
        f"{indent}    DataCopyExtParams nt_cpi_{uid}{{1, (uint32_t)(({cnt_expr}) * {bpe}), 0, 0, 0}};",
        f"{indent}    DataCopyPadExtParams<{c_type}> nt_padi_{uid}{{false, 0, 0, ({c_type})0}};",
        f"{indent}    DataCopyPad({dst_expr}, {gt_name}[{gm_off_expr}], nt_cpi_{uid}, nt_padi_{uid});",
        f"{indent}}}",
    ]


def _emit_dma_out(
    gm_base: str,
    gm_off_expr: str,
    src_expr: str,
    cnt_expr: str,
    bpe: int,
    indent: str,
    uid: str,
    gt_name: str,
) -> list[str]:
    aligned = _dma_aligned(gm_base, gm_off_expr, cnt_expr, bpe)

    return [
        f"{indent}if ({aligned}) {{",
        f"{indent}    DataCopy({gt_name}[{gm_off_expr}], {src_expr}, (uint32_t)({cnt_expr}));",
        f"{indent}}} else {{",
        f"{indent}    DataCopyExtParams nt_cpo_{uid}{{1, (uint32_t)(({cnt_expr}) * {bpe}), 0, 0, 0}};",
        f"{indent}    DataCopyPad({gt_name}[{gm_off_expr}], {src_expr}, nt_cpo_{uid});",
        f"{indent}}}",
    ]
