"""Export a lowered NineToothed Triton kernel for a native MUSA caller."""

import os
import sys
from contextlib import contextmanager

from ninetoothed.backends.materializers._triton_aot import (
    TritonAotExporter,
    elf64_image,
    llir_entry_params,
    property_attrs,
)


class _SafeIrBuilder:
    """Proxy pybind11 `ir.builder` dynamic attributes on Python 3.11 + Triton 3.1."""

    def __init__(self, inner):
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_extras", {})

    def __getattr__(self, name):
        extras = object.__getattribute__(self, "_extras")

        if name in extras:
            return extras[name]
        return getattr(object.__getattribute__(self, "_inner"), name)

    def __setattr__(self, name, value):
        object.__getattribute__(self, "_extras")[name] = value


class _MooreAotExporter(TritonAotExporter):
    def __init__(self, en_wmma):
        self._en_wmma = en_wmma

    def _load_attrs_descriptor(self):
        try:
            from triton.backends.compiler import AttrsDescriptor
        except ImportError:
            from triton.compiler.compiler import AttrsDescriptor

        return AttrsDescriptor

    def _attributes(self, descriptor, arg_names, constants, divisible_symbols):
        indices = sorted(
            {
                arg_names.index(symbol)
                for symbol in divisible_symbols
                if symbol not in constants
            }
        )

        if hasattr(descriptor(), "arg_properties"):
            return property_attrs(descriptor, indices)
        return descriptor(divisible_by_16=set(indices), equal_to_1=set())

    def _compile_options(self, num_warps, num_stages):
        options = super()._compile_options(num_warps, num_stages)
        options["en_wmma"] = bool(self._en_wmma)

        return options

    @contextmanager
    def _compile_context(self):
        # A host CC setting can interfere with MUSA compiler probes.
        saved_cc = os.environ.pop("CC", None)
        ir_mod = None
        orig_builder = None

        if sys.version_info[:2] == (3, 11):
            import triton

            if triton.__version__.startswith("3.1."):
                from triton._C.libtriton import ir as ir_mod

                orig_builder = ir_mod.builder

                def _wrapped_builder(ctx):
                    return _SafeIrBuilder(orig_builder(ctx))

                ir_mod.builder = _wrapped_builder

        try:
            yield
        finally:
            if ir_mod is not None and orig_builder is not None:
                ir_mod.builder = orig_builder

            if saved_cc is not None:
                os.environ["CC"] = saved_cc

    def _validate_image(self, compiled, runtime_signature):
        info = compiled.metadata
        llir = compiled.asm.get("llir", "")

        if info.target.backend != "musa" or "mtgpu_kernel" not in llir:
            raise ValueError(f"Expected MUSA mtgpu target, got {info.target}.")

        entry, params = llir_entry_params(llir, info.name, "MUSA")

        if len(params) != len(runtime_signature):
            raise ValueError(
                f"Unexpected MUSA kernel ABI ({len(params)} != {len(runtime_signature)}): "
                f"{entry}."
            )

        image = elf64_image(compiled, "mubin", "expected an ELF64 MUSA .mubin image")

        return image, {"en_wmma": bool(self._en_wmma)}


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
            default in MUSA Triton; set `True` for low-precision `tl.dot` kernels).
    """
    return _MooreAotExporter(en_wmma).export(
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
