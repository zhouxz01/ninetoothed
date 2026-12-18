"""Export a lowered NineToothed Triton kernel for a native NVIDIA CUDA caller."""

from pathlib import Path
import re

from ninetoothed.compiler.runtime import import_python_module


def _split_top_level_params(param_list: str) -> list[str]:
    """Split a comma-separated LLIR parameter list while respecting nested parens."""
    stripped = param_list.strip()
    if not stripped:
        return []
    params = []
    start = 0
    depth = 0
    for idx, ch in enumerate(stripped):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            params.append(stripped[start:idx].strip())
            start = idx + 1
    params.append(stripped[start:].strip())
    return params


def _verify_cuda_abi(compiled, runtime_types: list[str]) -> None:
    """Check the Triton 3.6 LLIR and PTX launch ABI on sm_80+ GPUs."""
    info = compiled.metadata
    target = info.target
    if target.backend != "cuda" or target.arch < 80 or target.warp_size != 32:
        raise ValueError(
            f"expected CUDA sm_80+ (Ampere/Ada) with 32-thread warps, got {target}"
        )
    if info.global_scratch_size != 0 or info.profile_scratch_size != 0:
        raise ValueError(
            f"unexpected non-zero scratch ({info.global_scratch_size}, "
            f"{info.profile_scratch_size})"
        )

    expected_is_ptr = [kind.startswith("*") for kind in runtime_types] + [True, True]
    entry_name = info.name

    llir = compiled.asm.get("llir", "")
    marker = f"define ptx_kernel void @{entry_name}("
    entry_line = next(
        (line for line in llir.splitlines() if marker in line),
        None,
    )
    if entry_line is None:
        raise ValueError(f"CUDA kernel entry @{entry_name} not found in LLIR")

    tail = entry_line.split(marker, 1)[1]
    depth = 1
    closing_idx = -1
    for idx, ch in enumerate(tail):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                closing_idx = idx
                break
    if closing_idx < 0:
        raise ValueError(f"malformed CUDA LLIR signature: {entry_line}")

    llir_params = _split_top_level_params(tail[:closing_idx])
    if [param.startswith("ptr") for param in llir_params] != expected_is_ptr:
        raise ValueError(f"unexpected CUDA LLIR parameter ABI: {entry_line}")

    ptx = compiled.asm.get("ptx", "")
    ptx_match = re.search(rf"\.entry\s+{re.escape(entry_name)}\s*\((.*?)\)", ptx, re.S)
    if ptx_match is None:
        raise ValueError(f"CUDA kernel entry {entry_name} not found in PTX")
    ptx_params = re.findall(r"\.param\s+([^,\n]+)", ptx_match.group(1))
    if [".ptr" in param for param in ptx_params] != expected_is_ptr:
        raise ValueError(f"unexpected CUDA PTX parameter ABI: {ptx_match.group(0)}")


def export_nvidia(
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
    """Compile a lowered NineToothed Triton artifact to an embedded CUDA `.inc`.

    Views follow the order of the SSA inputs. Rank-zero scalars pass a pointer
    to host scalar storage. Triton 3.6 appends two zero-byte trailing scratch
    pointers (`global_scratch`, `profile_scratch`) to the PTX entry signature.
    """
    import triton
    from triton.compiler import ASTSource

    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    kernel_name = artifact.kernel_name
    if not re.fullmatch(r"[A-Za-z_]\w*", kernel_name):
        raise ValueError("kernel name must be a valid C identifier")

    source_path = out_dir / f"{kernel_name}.py"
    source_path.write_text(artifact.primary_source)
    kernel_fn = getattr(import_python_module(source_path), f"{kernel_name}_kernel")

    meta = artifact.metadata
    multiples = dict(divisible_by or {})
    declared_strides = dict(const_strides or {})
    fixed_layout = dict(constexpr_params or {})
    aligned_set = set(aligned_inputs)

    constants = {}
    checks = []
    divisible_symbols = set()
    bindings = {}

    for input_idx, value in enumerate(meta["ssa"]["inputs"]):
        attrs = value["type"]["attrs"]
        dtype = attrs["source_dtype"]
        param_name = value["name"]

        if attrs["source_ndim"]:
            if input_idx in aligned_set:
                aligned_set.remove(input_idx)
                divisible_symbols.add(param_name)
                checks.append(
                    f"  if (reinterpret_cast<uintptr_t>(views[{input_idx}].data) % 16 != 0) {{\n"
                    f'    throw std::invalid_argument("unaligned input {input_idx}");\n'
                    f"  }}"
                )
            bindings[param_name] = ("*" + dtype, f"&views[{input_idx}].data")
        else:
            bindings[param_name] = (dtype, f"views[{input_idx}].data")

        layout_fields = (
            ("sizes", attrs["source_shape"]),
            ("strides", attrs["source_strides"]),
        )
        for field_name, symbol_names in layout_fields:
            for axis, symbol in enumerate(symbol_names):
                bindings[symbol] = ("i64", f"&views[{input_idx}].{field_name}[{axis}]")
                key = (input_idx, field_name, axis)

                if key in fixed_layout:
                    expected = fixed_layout.pop(key)
                    if type(expected) is not int or expected < 0:
                        raise ValueError("expected a nonnegative integer layout constant")
                    if symbol in kernel_fn.arg_names:
                        constants[symbol] = expected
                    checks.append(
                        f"  if (views[{input_idx}].{field_name}[{axis}] != {expected}) {{\n"
                        f'    throw std::invalid_argument("layout mismatch");\n'
                        f"  }}"
                    )

                if key in multiples:
                    factor = multiples.pop(key)
                    if type(factor) is not int or factor != 16:
                        raise ValueError("divisibility factor must be 16")
                    if symbol in kernel_fn.arg_names:
                        divisible_symbols.add(symbol)
                    checks.append(
                        f"  if (views[{input_idx}].{field_name}[{axis}] % {factor} != 0) {{\n"
                        f'    throw std::invalid_argument("divisibility mismatch");\n'
                        f"  }}"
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
                        f"  }}"
                    )

    if declared_strides or aligned_set or multiples or fixed_layout:
        raise ValueError("unknown input index or layout axis in AOT hints")

    if "BLOCK" in kernel_fn.arg_names:
        constants["BLOCK"] = block

    types = {
        arg: "constexpr" if arg in constants else bindings[arg][0]
        for arg in kernel_fn.arg_names
    }
    attrs = {
        (kernel_fn.arg_names.index(symbol),): [["tt.divisibility", 16]]
        for symbol in sorted(divisible_symbols)
        if symbol in kernel_fn.arg_names and symbol not in constants
    }

    compiled = triton.compile(
        ASTSource(kernel_fn, types, constexprs=constants, attrs=attrs),
        options={"num_warps": num_warps, "num_stages": num_stages},
    )

    runtime_args = [arg for arg in kernel_fn.arg_names if arg not in constants]
    runtime_types = [bindings[arg][0] for arg in runtime_args]
    _verify_cuda_abi(compiled, runtime_types)

    image = compiled.asm["cubin"]
    if not image.startswith(b"\x7fELF\x02"):
        raise ValueError("expected an ELF64 CUDA .cubin image")

    info = compiled.metadata
    arg_ptrs = [
        f"const_cast<void*>(static_cast<const void*>({bindings[arg][1]}))"
        for arg in runtime_args
    ]
    arg_ptrs.extend(["&scratch", "&scratch"])
    checks_block = ("\n".join(checks) + "\n") if checks else ""
    args_joined = ",\n      ".join(arg_ptrs)
    image_bytes = ",".join(str(byte) for byte in image)
    threads = num_warps * info.target.warp_size

    inc_source = (
        f"\nvoid {kernel_name}(const View* views, uint64_t grid, void* stream) {{\n"
        f"  alignas(16) static const unsigned char image[] = {{{image_bytes}}};\n"
        f"{checks_block}"
        f"  static ModuleCache cache;\n"
        f"  CUdeviceptr scratch = 0;\n"
        f"  void* args[] = {{\n"
        f"      {args_joined},\n"
        f"  }};\n"
        f'  cache.launch(image, "{info.name}", grid, {threads}, '
        f"{info.shared}, stream, args);\n"
        f"}}\n"
    )
    (out_dir / f"{kernel_name}.inc").write_text(inc_source)

    return {
        "entry": info.name,
        "bytes": len(image),
        "signature": {arg: bindings[arg][0] for arg in runtime_args},
        "constants": constants,
        "warps": num_warps,
        "warp_size": info.target.warp_size,
        "shared": info.shared,
    }
