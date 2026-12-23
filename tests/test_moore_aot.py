"""Exercise the Moore Threads MUSA dynamic AOT ABI without a Python runtime."""

import os
from pathlib import Path

import pytest

import ninetoothed as nt
import ninetoothed.language as ntl
from ninetoothed.targets import default_platform_registry
from tests._triton_aot_test_utils import (
    PlatformCppConfig,
    assert_dynamic_add_metadata,
    compile_and_run_cpp,
    lower_bf16_add,
    materializer_include_dir,
    render_contracts_cpp,
    render_dynamic_add_cpp,
    render_gemm_cpp,
    render_null_context_cpp,
)

_CFG = PlatformCppConfig("ninetoothed::moore", "moore_aot.hpp", "musa", "musaStream_t")


def _dot_layout(lhs, rhs, out):
    return lhs.tile((16, 16)), rhs.tile((16, 16)), out.tile((16, 16))


def _dot_app(lhs, rhs, out):
    out = ntl.dot(lhs, rhs)  # noqa: F841


def _require_moore_musa():
    musa_root = (
        os.environ.get("MUSA_ROOT")
        or os.environ.get("MUSA_HOME")
        or os.environ.get("MUSA_PATH")
        or "/usr/local/musa"
    )

    if not Path(musa_root, "include", "musa.h").exists():
        pytest.skip("MUSA SDK headers required")

    import triton

    try:
        target = triton.runtime.driver.active.get_current_target()
    except Exception:
        pytest.skip("Active MUSA device required")

    if target.backend != "musa":
        pytest.skip("MUSA device required")

    return musa_root


def _run_cpp(
    tmp_path, name, source_text, musa_root, *, extra_flags=(), check_ldd=False
):
    source = tmp_path / f"{name}.cpp"
    source.write_text(source_text, encoding="utf-8")
    compile_and_run_cpp(
        source,
        tmp_path / name,
        include_dirs=(materializer_include_dir(), f"{musa_root}/include"),
        lib_dirs=(f"{musa_root}/lib",),
        libs=("musa", "musart"),
        extra_flags=extra_flags,
        check_no_python=check_ldd,
    )


def test_moore_s4000_platform_profile():
    profile = default_platform_registry().get("moore-threads-mtt-s4000")
    assert profile.compute_arch == "musa-22"
    assert profile.device_types == ("musa",)
    assert "aot" in profile.backend_modes["triton"]
    assert "jit" in profile.backend_modes["triton"]
    assert profile.metadata.get("warp_size") == 128


@pytest.mark.parametrize("rhs_stride", [None, 0, 1])
def test_moore_dynamic_aot(tmp_path, rhs_stride):
    musa_root = _require_moore_musa()
    from ninetoothed.backends.materializers import moore_aot

    specialized = rhs_stride is not None
    info = moore_aot.export_moore(
        lower_bf16_add("dynamic_add"),
        tmp_path,
        num_warps=2,
        num_stages=1,
        const_strides={(1, 0): rhs_stride} if specialized else {},
        aligned_inputs=(0,) if specialized else (),
    )
    assert_dynamic_add_metadata(info, specialized=specialized)
    _run_cpp(
        tmp_path,
        "test_dynamic_aot",
        render_dynamic_add_cpp(_CFG, "dynamic_add", n3=1027),
        musa_root,
        extra_flags=(
            f"-DSPECIALIZED={int(specialized)}",
            f"-DRHS_STRIDE={rhs_stride or 0}",
        ),
        check_ldd=True,
    )


def test_moore_launch_contracts(tmp_path):
    musa_root = _require_moore_musa()
    from ninetoothed.backends.materializers import moore_aot

    moore_aot.export_moore(
        lower_bf16_add("checked_add"),
        tmp_path,
        num_warps=2,
        num_stages=1,
        const_strides={(1, 0): 0},
        aligned_inputs=(0,),
        divisible_by={(2, "sizes", 0): 16},
        constexpr_params={(0, "strides", 0): 1},
    )
    _run_cpp(
        tmp_path, "contracts", render_contracts_cpp(_CFG, "checked_add"), musa_root
    )


def test_moore_null_context_launch(tmp_path):
    musa_root = _require_moore_musa()
    from ninetoothed.backends.materializers import moore_aot

    moore_aot.export_moore(
        lower_bf16_add("null_ctx_add"), tmp_path, num_warps=2, num_stages=1
    )
    _run_cpp(
        tmp_path, "null_ctx", render_null_context_cpp(_CFG, "null_ctx_add"), musa_root
    )


def test_moore_en_wmma_dot(tmp_path):
    musa_root = _require_moore_musa()
    from ninetoothed.backends.materializers import moore_aot
    from ninetoothed.compiler import lower

    specs = (
        nt.Tensor(2, dtype=nt.bfloat16, other=0),
        nt.Tensor(2, dtype=nt.bfloat16, other=0),
        nt.Tensor(2, dtype=nt.float32, other=0),
    )
    artifact = lower(
        _dot_layout,
        _dot_app,
        specs,
        backend="triton",
        kernel_name="wmma_dot",
        max_num_configs=1,
    )
    info = moore_aot.export_moore(
        artifact,
        tmp_path,
        num_warps=2,
        num_stages=1,
        const_strides={(0, 1): 1, (1, 1): 1, (2, 1): 1},
        en_wmma=True,
    )
    assert info["en_wmma"] is True
    _run_cpp(
        tmp_path,
        "wmma_dot",
        render_gemm_cpp(_CFG, "wmma_dot", m=16, n=16, k=16),
        musa_root,
    )
