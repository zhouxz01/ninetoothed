"""Export a lowered NineToothed Triton kernel for a native MetaX MACA caller."""

import re

from ninetoothed.backends.materializers._triton_aot import TritonAotExporter


def _verify_maca_abi(compiled, runtime_count):
    """Verify target metadata, zero scratch requirements, and LLIR arg count."""
    info = compiled.metadata

    if (
        info.target.backend != "maca"
        or info.target.warp_size != 64
        or not compiled.asm.get("mcfatbin")
    ):
        raise ValueError(f"Unsupported MACA target, got {info.target}.")

    if info.global_scratch_size or info.profile_scratch_size:
        raise ValueError("MACA AOT requires zero global and profile scratch.")

    llir = compiled.asm.get("llir", "")
    match = re.search(
        rf"define\s+metaxgpu_kernel\s+void\s+@{re.escape(info.name)}\((.*)\)\s*(?:#\d+\s*)?\{{",
        llir,
    )

    if match is None:
        raise ValueError(f"Missing MACA LLIR entry for {info.name}.")

    llir_args = [a.strip() for a in match.group(1).split(",") if a.strip()]
    # Triton 3.6 MACA appends two scratch pointers (global_scratch, profile_scratch).

    if len(llir_args) != runtime_count + 2:
        raise ValueError(
            f"Unexpected MACA LLIR arg count for {info.name}: "
            f"got {len(llir_args)}, expected {runtime_count + 2}."
        )


class _MetaXAotExporter(TritonAotExporter):
    _source_encoding = "utf-8"
    _divisibility_first = True
    _invalid_divisor = "divisible_by currently supports divisor 16 only"
    _invalid_constant = "constexpr_params values must be non-negative int"
    _divisibility_mismatch = "{field} alignment mismatch at input {index}, axis {axis}"
    _layout_mismatch = "{field} mismatch at input {index}, axis {axis}"
    _constexpr_signature = True
    _constants_keyword = "constexprs"
    _report_compile_signature = True
    _scratch_declaration = "  void* scratch = nullptr;\n"

    def _kernel_name(self, artifact):
        return artifact.metadata["kernel_name"]

    def _kernel_source(self, artifact):
        return next(iter(artifact.sources.values()))

    def _attributes(self, _descriptor, arg_names, constants, divisible_symbols):
        indices = sorted({arg_names.index(symbol) for symbol in divisible_symbols})

        return {
            (index,): [["tt.divisibility", 16]]
            for index in indices
            if arg_names[index] not in constants
        }

    def _compile_options(self, num_warps, num_stages):
        options = {"num_warps": num_warps}

        if num_stages is not None:
            options["num_stages"] = num_stages
        return options

    def _validate_image(self, compiled, runtime_signature):
        _verify_maca_abi(compiled, len(runtime_signature))

        return compiled.asm["mcfatbin"], {}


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
    return _MetaXAotExporter().export(
        artifact,
        output_dir,
        block=block,
        num_warps=num_warps,
        num_stages=num_stages,
        const_strides=const_strides,
        aligned_inputs=aligned_inputs,
        divisible_by=divisible_by,
        constexpr_params=constexpr_params,
    )
