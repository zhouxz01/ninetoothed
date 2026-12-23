"""Exercise the Corex dynamic AOT ABI without a Python or PyTorch runtime."""

import os

import pytest

from tests._triton_aot_test_utils import (
    PlatformCppConfig,
    compile_and_run_cpp,
    lower_bf16_add,
    materializer_include_dir,
    render_contracts_cpp,
    render_dynamic_add_cpp,
    render_null_context_cpp,
)

_CFG = PlatformCppConfig(
    "ninetoothed::iluvatar", "iluvatar_aot.hpp", "cuda", "cudaStream_t"
)


def _require_corex():
    corex = os.environ.get("CUDA_HOME")

    if not corex:
        pytest.skip("Corex toolchain required")

    import triton

    if triton.runtime.driver.active.get_current_target().warp_size != 64:
        pytest.skip("Corex device required")

    return corex


def _run_cpp(tmp_path, name, source_text, corex, *, extra_flags=(), check_ldd=False):
    source = tmp_path / f"{name}.cpp"
    source.write_text(source_text, encoding="utf-8")
    compile_and_run_cpp(
        source,
        tmp_path / name,
        include_dirs=(materializer_include_dir(), f"{corex}/include"),
        lib_dirs=(f"{corex}/lib64",),
        libs=("cuda", "cudart"),
        extra_flags=extra_flags,
        check_no_python=check_ldd,
    )


@pytest.mark.parametrize("y_stride", [None, 0, 1])
def test_iluvatar_dynamic_aot(tmp_path, y_stride):
    corex = _require_corex()
    from ninetoothed.backends.materializers import iluvatar_aot

    specialized = y_stride is not None
    const_strides = {(1, 0): y_stride} if specialized else None
    meta = iluvatar_aot.export_iluvatar(
        lower_bf16_add("add_bf16"), tmp_path, const_strides=const_strides
    )
    assert meta["warp_size"] == 64 and meta["bytes"] > 0
    _run_cpp(
        tmp_path,
        "test",
        render_dynamic_add_cpp(_CFG, "add_bf16", n3=1027, guard=256),
        corex,
        extra_flags=(
            f"-DSPECIALIZED={int(specialized)}",
            f"-DRHS_STRIDE={y_stride or 0}",
        ),
        check_ldd=True,
    )


def test_iluvatar_launch_contracts(tmp_path):
    corex = _require_corex()
    from ninetoothed.backends.materializers import iluvatar_aot

    iluvatar_aot.export_iluvatar(
        lower_bf16_add("checked_add"),
        tmp_path,
        const_strides={(1, 0): 0},
        aligned_inputs=(0,),
        divisible_by={(2, "sizes", 0): 16},
    )
    _run_cpp(
        tmp_path,
        "contracts",
        render_contracts_cpp(_CFG, "checked_add", check_constexpr_stride=False),
        corex,
    )


def test_iluvatar_null_context_launch(tmp_path):
    corex = _require_corex()
    from ninetoothed.backends.materializers import iluvatar_aot

    iluvatar_aot.export_iluvatar(lower_bf16_add("null_ctx_add"), tmp_path)
    _run_cpp(tmp_path, "null_ctx", render_null_context_cpp(_CFG, "null_ctx_add"), corex)
