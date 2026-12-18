"""Export a lowered NineToothed Triton kernel for a native Corex caller."""

from pathlib import Path
import re

from ninetoothed.compiler.runtime import import_python_module


def _build_kernel_bindings(
    fn,
    meta,
    *,
    block,
    const_strides,
    aligned_inputs,
    divisible_by,
    constexpr_params,
):
    """Map SSA inputs and metadata symbols to Triton signatures and C++ checks."""
    multiples = dict(divisible_by or {})
    declared = dict(const_strides or {})
    fixed = dict(constexpr_params or {})
    aligned = set(aligned_inputs)
    constants = {}
    checks = []
    attributes = []
    bindings = {}

    for idx, value in enumerate(meta["ssa"]["inputs"]):
        attrs = value["type"]["attrs"]
        dtype = attrs["source_dtype"]
        if attrs["source_ndim"]:
            if idx in aligned:
                aligned.remove(idx)
                attributes.append(fn.arg_names.index(value["name"]))
                checks.append(
                    f"  if (reinterpret_cast<uintptr_t>(views[{idx}].data) % 16 != 0) {{\n"
                    f'    throw std::invalid_argument("unaligned input {idx}");\n'
                    "  }"
                )
            bindings[value["name"]] = ("*" + dtype, f"&views[{idx}].data")
        else:
            bindings[value["name"]] = (dtype, f"views[{idx}].data")

        for field, names in (
            ("sizes", attrs["source_shape"]),
            ("strides", attrs["source_strides"]),
        ):
            for axis, symbol in enumerate(names):
                bindings[symbol] = ("i64", f"&views[{idx}].{field}[{axis}]")
                if (idx, field, axis) in fixed:
                    expected = fixed.pop((idx, field, axis))
                    if type(expected) is not int or expected < 0:
                        raise ValueError("expected a nonnegative integer layout constant")
                    if symbol in fn.arg_names:
                        constants[symbol] = expected
                    checks.append(
                        f"  if (views[{idx}].{field}[{axis}] != {expected}) {{\n"
                        f'    throw std::invalid_argument("layout mismatch");\n'
                        "  }"
                    )
                if (idx, field, axis) in multiples:
                    factor = multiples.pop((idx, field, axis))
                    if type(factor) is not int or factor != 16:
                        raise ValueError("divisibility must be 16")
                    if symbol in fn.arg_names:
                        attributes.append(fn.arg_names.index(symbol))
                    checks.append(
                        f"  if (views[{idx}].{field}[{axis}] % {factor} != 0) {{\n"
                        f'    throw std::invalid_argument("divisibility mismatch");\n'
                        "  }"
                    )
                if field == "strides" and (idx, axis) in declared:
                    stride = declared.pop((idx, axis))
                    if type(stride) is not int or stride not in (0, 1):
                        raise ValueError("constant stride must be 0 or 1")
                    if symbol in fn.arg_names:
                        constants[symbol] = stride
                    checks.append(
                        f"  if (views[{idx}].strides[{axis}] != {stride}) {{\n"
                        f'    throw std::invalid_argument("stride mismatch at input {idx}, '
                        f'axis {axis}");\n'
                        "  }"
                    )

    if declared or aligned or multiples or fixed:
        raise ValueError("unknown input or stride axis")

    if "BLOCK" in fn.arg_names:
        constants["BLOCK"] = block

    return bindings, constants, attributes, checks


def export_iluvatar(
    artifact,
    directory,
    *,
    block=256,
    num_warps=4,
    num_stages=2,
    const_strides=None,
    aligned_inputs=(),
    divisible_by=None,
    constexpr_params=None,
):
    """Compile a lowered Triton artifact to an embedded Corex cubin launcher.

    Views follow the SSA input order. The caller passes a 1-D grid and the
    active device stream. Rank-0 scalars point to host storage. Contracts for
    alignment, divisibility (16), constant strides (0/1), and constexpr layout
    dimensions are verified before calling cuLaunchKernel.
    """
    import triton
    from triton.backends.compiler import AttrsDescriptor
    from triton.compiler import ASTSource

    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = artifact.kernel_name
    if not re.fullmatch(r"[A-Za-z_]\w*", name):
        raise ValueError("kernel name must be a C identifier")

    source_path = out_dir / f"{name}.py"
    source_path.write_text(artifact.primary_source, encoding="utf-8")
    fn = getattr(import_python_module(source_path), f"{name}_kernel")

    bindings, constants, attributes, checks = _build_kernel_bindings(
        fn,
        artifact.metadata,
        block=block,
        const_strides=const_strides,
        aligned_inputs=aligned_inputs,
        divisible_by=divisible_by,
        constexpr_params=constexpr_params,
    )

    signature = {
        arg: bindings[arg][0] for arg in fn.arg_names if arg not in constants
    }
    desc = AttrsDescriptor()
    desc.property_values["tt.divisibility"] = 16
    desc.arg_properties["tt.divisibility"] = attributes
    desc._init_slots()

    result = triton.compile(
        ASTSource(fn, signature, constants=constants, attrs=desc),
        options={"num_warps": num_warps, "num_stages": num_stages},
    )
    info = result.metadata
    if info.target.backend != "cuda" or "iluvatar_kernel" not in result.asm.get("llir", ""):
        raise ValueError(f"expected Corex target, got {info.target}")

    # Verify Corex entry ABI parameter count matches the runtime argument list.
    entry = next(
        line
        for line in result.asm["llir"].splitlines()
        if line.startswith("define ") and f"@{info.name}(" in line
    )
    param_list = entry.split(f"@{info.name}(", 1)[1].rsplit(")", 1)[0]
    if len(param_list.split(",")) != len(signature):
        raise ValueError(f"unexpected Corex kernel ABI: {entry}")

    image = result.asm["cubin"]
    if not image.startswith(b"\x7fELF\x02"):
        raise ValueError("expected an ELF64 Corex image")

    params = [bindings[arg][1] for arg in fn.arg_names if arg not in constants]
    arg_exprs = ", ".join(
        f"const_cast<void*>(static_cast<const void*>({expr}))" for expr in params
    )
    check_block = "\n".join(checks)
    byte_csv = ",".join(map(str, image))
    threads = num_warps * info.target.warp_size

    unit = (
        f"\nvoid {name}(const View* views, uint64_t grid, void* stream) {{\n"
        f"  alignas(16) static const unsigned char image[] = {{{byte_csv}}};\n"
        f"{check_block}\n"
        "  static ModuleCache cache;\n"
        f"  void* args[] = {{{arg_exprs}}};\n"
        f'  cache.launch(image, "{info.name}", grid, {threads}, {info.shared}, '
        "stream, args);\n"
        "}\n"
    )
    (out_dir / f"{name}.inc").write_text(unit, encoding="utf-8")

    return {
        "entry": info.name,
        "bytes": len(image),
        "signature": signature,
        "constants": constants,
        "warps": num_warps,
        "warp_size": info.target.warp_size,
        "shared": info.shared,
    }
