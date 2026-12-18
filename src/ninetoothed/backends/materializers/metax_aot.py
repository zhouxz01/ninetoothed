"""Export a lowered NineToothed Triton kernel for a native MetaX MACA caller."""

from pathlib import Path
import re

from ninetoothed.compiler.runtime import import_python_module


def _verify_maca_abi(compiled, runtime_count):
    """Verify target metadata, zero scratch requirements, and LLIR arg count."""
    info = compiled.metadata
    if (
        info.target.backend != "maca"
        or info.target.warp_size != 64
        or not compiled.asm.get("mcfatbin")
    ):
        raise ValueError(f"unsupported MACA target, got {info.target}")
    if info.global_scratch_size or info.profile_scratch_size:
        raise ValueError("MACA AOT requires zero global and profile scratch")

    llir = compiled.asm.get("llir", "")
    match = re.search(
        rf"define\s+metaxgpu_kernel\s+void\s+@{re.escape(info.name)}\((.*)\)\s*(?:#\d+\s*)?\{{",
        llir,
    )
    if match is None:
        raise ValueError(f"missing MACA LLIR entry for {info.name}")
    llir_args = [a.strip() for a in match.group(1).split(",") if a.strip()]
    # Triton 3.6 MACA appends two scratch pointers (global_scratch, profile_scratch).
    if len(llir_args) != runtime_count + 2:
        raise ValueError(
            f"unexpected MACA LLIR arg count for {info.name}: "
            f"got {len(llir_args)}, expected {runtime_count + 2}"
        )


def _build_bindings(
    kernel_fn,
    meta,
    *,
    block,
    const_strides,
    aligned_inputs,
    divisible_by,
    constexpr_params,
):
    """Map lowered SSA inputs to Triton signatures, attributes, and C++ guards."""
    declared_strides = dict(const_strides or {})
    aligned_set = set(aligned_inputs)
    multiples = dict(divisible_by or {})
    fixed_layout = dict(constexpr_params or {})
    constants = {}
    checks = []
    divisible_indices = set()
    bindings = {}

    for input_idx, value in enumerate(meta["ssa"]["inputs"]):
        attrs = value["type"]["attrs"]
        dtype = attrs["source_dtype"]
        if attrs["source_ndim"]:
            if input_idx in aligned_set:
                aligned_set.remove(input_idx)
                divisible_indices.add(kernel_fn.arg_names.index(value["name"]))
                checks.append(
                    f"  if (reinterpret_cast<uintptr_t>(views[{input_idx}].data) % 16 != 0) {{\n"
                    f'    throw std::invalid_argument("unaligned input {input_idx}");\n'
                    "  }"
                )
            bindings[value["name"]] = ("*" + dtype, f"&views[{input_idx}].data")
        else:
            bindings[value["name"]] = (dtype, f"views[{input_idx}].data")

        for field_name, symbol_names in (
            ("sizes", attrs["source_shape"]),
            ("strides", attrs["source_strides"]),
        ):
            for axis, symbol in enumerate(symbol_names):
                bindings[symbol] = ("i64", f"&views[{input_idx}].{field_name}[{axis}]")
                key = (input_idx, field_name, axis)
                if key in multiples:
                    divisor = multiples.pop(key)
                    if type(divisor) is not int or divisor != 16:
                        raise ValueError("divisible_by currently supports divisor 16 only")
                    if symbol in kernel_fn.arg_names:
                        divisible_indices.add(kernel_fn.arg_names.index(symbol))
                    checks.append(
                        f"  if (views[{input_idx}].{field_name}[{axis}] % {divisor} != 0) {{\n"
                        f'    throw std::invalid_argument("{field_name} alignment mismatch at '
                        f'input {input_idx}, axis {axis}");\n'
                        "  }"
                    )
                if key in fixed_layout:
                    val = fixed_layout.pop(key)
                    if type(val) is not int or val < 0:
                        raise ValueError("constexpr_params values must be non-negative int")
                    if symbol in kernel_fn.arg_names:
                        constants[symbol] = val
                    checks.append(
                        f"  if (views[{input_idx}].{field_name}[{axis}] != {val}) {{\n"
                        f'    throw std::invalid_argument("{field_name} mismatch at input '
                        f'{input_idx}, axis {axis}");\n'
                        "  }"
                    )
                if field_name == "strides" and (input_idx, axis) in declared_strides:
                    stride = declared_strides.pop((input_idx, axis))
                    if type(stride) is not int or stride not in (0, 1):
                        raise ValueError("constant stride must be 0 or 1")
                    if symbol in kernel_fn.arg_names:
                        constants[symbol] = stride
                    checks.append(
                        f"  if (views[{input_idx}].strides[{axis}] != {stride}) {{\n"
                        f'    throw std::invalid_argument("stride mismatch at input '
                        f'{input_idx}, axis {axis}");\n'
                        "  }"
                    )

    if declared_strides or aligned_set or multiples or fixed_layout:
        raise ValueError("unknown input index or layout axis in AOT hints")
    if "BLOCK" in kernel_fn.arg_names:
        constants["BLOCK"] = block

    return bindings, constants, divisible_indices, checks


def export_metax(
    artifact,
    output_dir,
    *,
    block=256,
    num_warps=4,
    num_stages=None,
    const_strides=None,
    aligned_inputs=(),
    divisible_by=None,
    constexpr_params=None,
):
    """Compile a lowered NineToothed Triton artifact into a C++ .inc launcher."""
    import triton
    from triton.compiler import ASTSource

    meta = artifact.metadata
    name = meta["kernel_name"]
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    source = out_dir / f"{name}.py"
    source.write_text(next(iter(artifact.sources.values())), encoding="utf-8")
    kernel_fn = getattr(import_python_module(source), f"{name}_kernel")

    bindings, constants, divisible_indices, checks = _build_bindings(
        kernel_fn,
        meta,
        block=block,
        const_strides=const_strides,
        aligned_inputs=aligned_inputs,
        divisible_by=divisible_by,
        constexpr_params=constexpr_params,
    )
    signature = {
        arg: "constexpr" if arg in constants else bindings[arg][0]
        for arg in kernel_fn.arg_names
    }
    attrs = {
        (idx,): [["tt.divisibility", 16]]
        for idx in sorted(divisible_indices)
        if kernel_fn.arg_names[idx] not in constants
    }
    options = {"num_warps": num_warps}
    if num_stages is not None:
        options["num_stages"] = num_stages

    compiled = triton.compile(
        ASTSource(kernel_fn, signature, constexprs=constants, attrs=attrs),
        options=options,
    )
    runtime_args = [arg for arg in kernel_fn.arg_names if arg not in constants]
    _verify_maca_abi(compiled, len(runtime_args))

    image = compiled.asm["mcfatbin"]
    info = compiled.metadata
    arg_ptrs = [
        f"const_cast<void*>(static_cast<const void*>({bindings[arg][1]}))"
        for arg in runtime_args
    ]
    checks_block = ("\n".join(checks) + "\n") if checks else ""
    args_joined = ",\n      ".join(arg_ptrs + ["&scratch", "&scratch"])
    image_bytes = ",".join(str(b) for b in image)
    threads = num_warps * info.target.warp_size

    unit = (
        f"\nvoid {name}(const View* views, uint64_t grid, void* stream) {{\n"
        f"  alignas(16) static const unsigned char image[] = {{{image_bytes}}};\n"
        f"{checks_block}"
        f"  static ModuleCache cache;\n"
        f"  void* scratch = nullptr;\n"
        f"  void* args[] = {{\n"
        f"      {args_joined},\n"
        f"  }};\n"
        f'  cache.launch(image, "{info.name}", grid, {threads}, '
        f"{info.shared}, stream, args);\n"
        f"}}\n"
    )
    (out_dir / f"{name}.inc").write_text(unit, encoding="utf-8")
    return {
        "entry": info.name,
        "bytes": len(image),
        "signature": signature,
        "warps": num_warps,
        "warp_size": info.target.warp_size,
        "shared": info.shared,
    }
