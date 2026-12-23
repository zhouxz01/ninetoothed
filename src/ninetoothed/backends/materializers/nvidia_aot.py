"""Export a lowered NineToothed Triton kernel for a native NVIDIA CUDA caller."""

import re

from ninetoothed.backends.materializers._triton_aot import (
    TritonAotExporter,
    elf64_image,
    llir_entry_params,
)


def _verify_cuda_abi(compiled, runtime_types: list[str]) -> None:
    """Check the Triton 3.6 LLIR and PTX launch ABI on sm_80+ GPUs."""
    info = compiled.metadata
    target = info.target

    if target.backend != "cuda" or target.arch < 80 or target.warp_size != 32:
        raise ValueError(
            f"Expected CUDA sm_80+ (Ampere/Ada) with 32-thread warps, got {target}."
        )

    if info.global_scratch_size != 0 or info.profile_scratch_size != 0:
        raise ValueError(
            f"Unexpected non-zero scratch ({info.global_scratch_size}, "
            f"{info.profile_scratch_size})."
        )

    expected_is_ptr = [kind.startswith("*") for kind in runtime_types] + [True, True]
    entry_name = info.name

    entry_line, llir_params = llir_entry_params(
        compiled.asm.get("llir", ""), entry_name, "CUDA", "ptx_kernel"
    )

    if [param.startswith("ptr") for param in llir_params] != expected_is_ptr:
        raise ValueError(f"Unexpected CUDA LLIR parameter ABI: {entry_line}.")

    ptx = compiled.asm.get("ptx", "")
    ptx_match = re.search(rf"\.entry\s+{re.escape(entry_name)}\s*\((.*?)\)", ptx, re.S)

    if ptx_match is None:
        raise ValueError(f"CUDA kernel entry {entry_name} not found in PTX.")

    ptx_params = re.findall(r"\.param\s+([^,\n]+)", ptx_match.group(1))

    if [".ptr" in param for param in ptx_params] != expected_is_ptr:
        raise ValueError(f"Unexpected CUDA PTX parameter ABI: {ptx_match.group(0)}.")


class _NvidiaAotExporter(TritonAotExporter):
    _aligned_input_must_be_present = False
    _constexpr_signature = True
    _constants_keyword = "constexprs"
    _scratch_declaration = "  CUdeviceptr scratch = 0;\n"

    def _attributes(self, _descriptor, arg_names, constants, divisible_symbols):
        return {
            (arg_names.index(symbol),): [["tt.divisibility", 16]]
            for symbol in sorted(set(divisible_symbols))
            if symbol in arg_names and symbol not in constants
        }

    def _validate_image(self, compiled, runtime_signature):
        _verify_cuda_abi(compiled, list(runtime_signature.values()))

        return elf64_image(compiled, "cubin", "expected an ELF64 CUDA .cubin image"), {}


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
    return _NvidiaAotExporter().export(
        artifact,
        directory,
        block=block,
        num_warps=num_warps,
        num_stages=num_stages,
        const_strides=const_strides,
        aligned_inputs=aligned_inputs,
        divisible_by=divisible_by,
        constexpr_params=constexpr_params,
    )
