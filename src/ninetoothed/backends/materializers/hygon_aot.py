"""Export a lowered NineToothed Triton kernel for a native Hygon HIP caller."""

from ninetoothed.backends.materializers._triton_aot import (
    TritonAotExporter,
    elf64_image,
    llir_entry_params,
)


def _verify_hip_abi(compiled, runtime_types: list[str]) -> bool:
    """Verify Triton 3.1 HIP LLIR/AMDGCN ABI on Hygon gfx9xx (0 hidden scratch ptrs)."""
    info = compiled.metadata
    target = info.target

    if (
        target.backend != "hip"
        or not isinstance(target.arch, str)
        or not target.arch.startswith("gfx9")
        or target.warp_size != 64
    ):
        raise ValueError(
            f"Expected Hygon HIP gfx9xx with 64-thread waves, got {target}."
        )

    global_scratch = getattr(info, "global_scratch_size", 0) or 0
    profile_scratch = getattr(info, "profile_scratch_size", 0) or 0

    if global_scratch != 0 or profile_scratch != 0:
        raise ValueError(
            f"Unexpected non-zero scratch ({global_scratch}, {profile_scratch})."
        )

    expected_is_ptr = [kind.startswith("*") for kind in runtime_types]
    entry_name = info.name

    entry_line, llir_params = llir_entry_params(
        compiled.asm.get("llir", ""), entry_name, "HIP", "amdgpu_kernel"
    )

    if [param.startswith("ptr") for param in llir_params] != expected_is_ptr:
        raise ValueError(f"Unexpected HIP LLIR parameter ABI: {entry_line}.")

    amdgcn = compiled.asm.get("amdgcn", "")

    if f"{entry_name}:" not in amdgcn:
        raise ValueError(f"HIP kernel entry {entry_name} not found in AMDGCN.")
    return ("v_mmac_" in amdgcn) or ("v_mfma_" in amdgcn)


class _HygonAotExporter(TritonAotExporter):
    _encoding = "utf-8"
    _aligned_input_must_be_present = False
    _constexpr_signature = True

    def _load_attrs_descriptor(self):
        from triton.compiler.compiler import AttrsDescriptor

        return AttrsDescriptor

    def _attributes(self, descriptor, arg_names, constants, divisible_symbols):
        indices = {
            arg_names.index(symbol)
            for symbol in divisible_symbols
            if symbol in arg_names and symbol not in constants
        }

        return descriptor(divisible_by_16=indices, equal_to_1=set())

    def _validate_image(self, compiled, runtime_signature):
        has_mmac = _verify_hip_abi(compiled, list(runtime_signature.values()))
        image = elf64_image(
            compiled, "hsaco", "expected an ELF64 AMDGPU .hsaco image", machine=224
        )

        return image, {"has_mmac": has_mmac}


def export_hygon(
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
    """Compile a lowered NineToothed Triton artifact to an embedded HIP `.inc`.

    Views follow the order of the SSA inputs. Rank-zero scalars pass a pointer
    to host scalar storage. Triton 3.1 on Hygon gfx9xx emits zero trailing
    scratch pointers in the AMDGCN/LLIR entry signature.
    """
    return _HygonAotExporter().export(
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
