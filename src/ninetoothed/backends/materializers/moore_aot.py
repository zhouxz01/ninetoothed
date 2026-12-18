"""Export a lowered NineToothed Triton kernel for a native MUSA caller."""

import os
from pathlib import Path
import re

from ninetoothed.compiler.runtime import import_python_module


def _count_llir_parameters(llir: str, entry_name: str) -> tuple[str, int]:
    """Return the LLIR entry line and its top-level parameter count."""
    marker = f"@{entry_name}("
    entry_line = next(
        (
            line
            for line in llir.splitlines()
            if line.startswith("define ") and marker in line
        ),
        None,
    )
    if entry_line is None:
        raise ValueError(f"MUSA kernel entry @{entry_name} not found in LLIR")

    tail = entry_line.split(marker, 1)[1]
    depth = 1
    closing_index = -1
    for idx, ch in enumerate(tail):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                closing_index = idx
                break
    if closing_index < 0:
        raise ValueError(f"malformed MUSA LLIR signature: {entry_line}")

    param_list = tail[:closing_index].strip()
    if not param_list:
        return entry_line, 0
    param_count = 1
    nested_depth = 0
    for ch in param_list:
        if ch == "(":
            nested_depth += 1
        elif ch == ")":
            nested_depth -= 1
        elif ch == "," and nested_depth == 0:
            param_count += 1
    return entry_line, param_count


def export_moore(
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
    en_wmma=False,
):
    """Compile a lowered NineToothed Triton artifact to an embedded MUSA `.inc`.

    Views follow the order of the SSA inputs. Rank-zero scalars pass a pointer
    to host scalar storage.

    Args:
        artifact: Lowered NineToothed Triton artifact.
        directory: Output directory for the `.py` source and `.inc` C++ wrapper.
        block: Value for `BLOCK` constexpr parameter if present.
        num_warps: Warps per block (MTT S4000 uses 128 threads per warp).
        num_stages: Software pipelining stages.
        const_strides: Mapping `(input_idx, axis) -> 0 | 1` compiled as constexpr.
        aligned_inputs: Input indices guaranteed 16-byte aligned.
        divisible_by: Mapping `(input_idx, "sizes" | "strides", axis) -> 16`.
        constexpr_params: Mapping `(input_idx, "sizes" | "strides", axis) -> int`.
        en_wmma: Enable hardware WMMA matrix units on `mp_22` (disabled by
            default in MUSA Triton 3.2; set `True` for `tl.dot` kernels).
    """
    import triton
    from triton.backends.compiler import AttrsDescriptor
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
    divisible_args = []
    bindings = {}

    for input_idx, value in enumerate(meta["ssa"]["inputs"]):
        attrs = value["type"]["attrs"]
        dtype = attrs["source_dtype"]
        param_name = value["name"]

        if attrs["source_ndim"]:
            if input_idx in aligned_set:
                aligned_set.remove(input_idx)
                divisible_args.append(kernel_fn.arg_names.index(param_name))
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
                        divisible_args.append(kernel_fn.arg_names.index(symbol))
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

    signature = {
        arg: bindings[arg][0]
        for arg in kernel_fn.arg_names
        if arg not in constants
    }

    attrs_desc = AttrsDescriptor()
    attrs_desc.property_values["tt.divisibility"] = 16
    attrs_desc.arg_properties["tt.divisibility"] = sorted(set(divisible_args))
    attrs_desc._init_slots()

    compile_options = {
        "num_warps": num_warps,
        "num_stages": num_stages,
        "en_wmma": bool(en_wmma),
    }

    # Pure AOT compilation does not build a JIT C launcher; remove CC so a
    # host `CC=g++` setting cannot interfere with MUSA compiler probes.
    saved_cc = os.environ.pop("CC", None)
    try:
        compiled = triton.compile(
            ASTSource(kernel_fn, signature, constants=constants, attrs=attrs_desc),
            options=compile_options,
        )
    finally:
        if saved_cc is not None:
            os.environ["CC"] = saved_cc

    info = compiled.metadata
    llir = compiled.asm.get("llir", "")
    if info.target.backend != "musa" or "mtgpu_kernel" not in llir:
        raise ValueError(f"expected MUSA mtgpu target, got {info.target}")

    entry_line, llir_param_count = _count_llir_parameters(llir, info.name)
    if llir_param_count != len(signature):
        raise ValueError(
            f"unexpected MUSA kernel ABI ({llir_param_count} != {len(signature)}): "
            f"{entry_line}"
        )

    image = compiled.asm["mubin"]
    if not image.startswith(b"\x7fELF\x02"):
        raise ValueError("expected an ELF64 MUSA .mubin image")

    arg_ptrs = [
        f"const_cast<void*>(static_cast<const void*>({bindings[arg][1]}))"
        for arg in kernel_fn.arg_names
        if arg not in constants
    ]
    checks_block = ("\n".join(checks) + "\n") if checks else ""
    args_joined = ",\n      ".join(arg_ptrs)
    image_bytes = ",".join(str(byte) for byte in image)
    threads = num_warps * info.target.warp_size

    inc_source = (
        f"\nvoid {kernel_name}(const View* views, uint64_t grid, void* stream) {{\n"
        f"  alignas(16) static const unsigned char image[] = {{{image_bytes}}};\n"
        f"{checks_block}"
        f"  static ModuleCache cache;\n"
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
        "signature": signature,
        "constants": constants,
        "warps": num_warps,
        "warp_size": info.target.warp_size,
        "shared": info.shared,
        "en_wmma": bool(en_wmma),
    }
