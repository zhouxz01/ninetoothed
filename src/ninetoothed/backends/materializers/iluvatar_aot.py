"""Export a lowered NineToothed Triton kernel for a native Corex caller."""

from ninetoothed.backends.materializers._triton_aot import (
    TritonAotExporter,
    elf64_image,
    property_attrs,
)


class _IluvatarAotExporter(TritonAotExporter):
    _encoding = "utf-8"
    _invalid_name = "kernel name must be a C identifier"
    _unknown_layout = "unknown input or stride axis"
    _invalid_divisor = "divisibility must be 16"
    _compact_args = True

    def _load_attrs_descriptor(self):
        from triton.backends.compiler import AttrsDescriptor

        return AttrsDescriptor

    def _attributes(self, descriptor, arg_names, constants, divisible_symbols):
        return property_attrs(
            descriptor, [arg_names.index(arg) for arg in divisible_symbols]
        )

    def _validate_image(self, compiled, runtime_signature):
        info = compiled.metadata

        if info.target.backend != "cuda" or "iluvatar_kernel" not in compiled.asm.get(
            "llir", ""
        ):
            raise ValueError(f"Expected Corex target, got {info.target}.")

        # Corex's LLIR has one parameter per runtime argument.
        entry = next(
            line
            for line in compiled.asm["llir"].splitlines()
            if line.startswith("define ") and f"@{info.name}(" in line
        )
        param_list = entry.split(f"@{info.name}(", 1)[1].rsplit(")", 1)[0]

        if len(param_list.split(",")) != len(runtime_signature):
            raise ValueError(f"Unexpected Corex kernel ABI: {entry}.")
        return elf64_image(compiled, "cubin", "expected an ELF64 Corex image"), {}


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
    return _IluvatarAotExporter().export(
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
