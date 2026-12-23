"""Exercise the Hygon DCU (gfx9xx) Triton 3.1 dynamic HIP AOT ABI without Python."""

import os
from pathlib import Path

import pytest

from ninetoothed.targets import default_platform_registry
from tests._triton_aot_test_utils import (
    PlatformCppConfig,
    assert_dynamic_add_metadata,
    compile_and_run_cpp,
    lower_bf16_add,
    lower_gemm,
    materializer_include_dir,
    render_contracts_cpp,
    render_dynamic_add_cpp,
    render_gemm_cpp,
    render_null_context_cpp,
)

_CFG = PlatformCppConfig("ninetoothed::hygon", "hygon_aot.hpp", "hip", "hipStream_t")


def _require_hygon_dcu():
    dtk_root = os.environ.get("DTK_ROOT") or os.environ.get("ROCM_PATH") or "/opt/dtk"

    if not Path(dtk_root, "include", "hip", "hip_runtime_api.h").exists():
        pytest.skip("DTK HIP headers required")

    import triton

    target = triton.runtime.driver.active.get_current_target()

    if (
        target.backend != "hip"
        or not isinstance(target.arch, str)
        or not target.arch.startswith("gfx9")
        or target.warp_size != 64
    ):
        pytest.skip("Hygon gfx9xx DCU required")

    return dtk_root


def _run_cpp(tmp_path, name, source_text, dtk_root, *, extra_flags=(), check_ldd=False):
    lib_dir = Path(dtk_root, "lib")

    if not (lib_dir / "libamdhip64.so").exists():
        lib_dir = Path(dtk_root, "lib64")

    source = tmp_path / f"{name}.cpp"
    source.write_text(source_text, encoding="utf-8")
    compile_and_run_cpp(
        source,
        tmp_path / name,
        include_dirs=(materializer_include_dir(), f"{dtk_root}/include"),
        lib_dirs=(lib_dir,),
        libs=("amdhip64",),
        extra_flags=extra_flags,
        check_no_python=check_ldd,
    )


def test_hygon_bw1000_platform_profile():
    profile = default_platform_registry().get("hygon-bw1000")
    assert profile.compute_arch == "gfx936"
    assert profile.device_types == ("cuda",)
    assert "aot" in profile.backend_modes["triton"]
    assert "jit" in profile.backend_modes["triton"]


@pytest.mark.parametrize("rhs_stride", [None, 0, 1])
def test_hygon_dynamic_aot(tmp_path, rhs_stride):
    dtk_root = _require_hygon_dcu()
    from ninetoothed.backends.materializers import hygon_aot

    specialized = rhs_stride is not None
    info = hygon_aot.export_hygon(
        lower_bf16_add("dynamic_add"),
        tmp_path,
        num_warps=4,
        num_stages=1,
        const_strides={(1, 0): rhs_stride} if specialized else {},
        aligned_inputs=(0, 2) if specialized else (),
    )
    assert_dynamic_add_metadata(info, specialized=specialized)
    _run_cpp(
        tmp_path,
        "test_dynamic_aot",
        render_dynamic_add_cpp(_CFG, "dynamic_add"),
        dtk_root,
        extra_flags=(
            f"-DSPECIALIZED={int(specialized)}",
            f"-DRHS_STRIDE={rhs_stride or 0}",
        ),
        check_ldd=True,
    )


def test_hygon_launch_contracts(tmp_path):
    dtk_root = _require_hygon_dcu()
    from ninetoothed.backends.materializers import hygon_aot

    hygon_aot.export_hygon(
        lower_bf16_add("checked_add"),
        tmp_path,
        num_warps=4,
        num_stages=1,
        const_strides={(1, 0): 0},
        aligned_inputs=(0,),
        divisible_by={(2, "sizes", 0): 16},
        constexpr_params={(0, "strides", 0): 1},
    )
    _run_cpp(tmp_path, "contracts", render_contracts_cpp(_CFG, "checked_add"), dtk_root)


def test_hygon_null_context_launch(tmp_path):
    dtk_root = _require_hygon_dcu()
    from ninetoothed.backends.materializers import hygon_aot

    hygon_aot.export_hygon(
        lower_bf16_add("null_ctx_add"), tmp_path, num_warps=4, num_stages=1
    )
    _run_cpp(
        tmp_path, "null_ctx", render_null_context_cpp(_CFG, "null_ctx_add"), dtk_root
    )


def test_hygon_mmac_dot(tmp_path):
    dtk_root = _require_hygon_dcu()
    from ninetoothed.backends.materializers import hygon_aot

    info = hygon_aot.export_hygon(
        lower_gemm("mmac_gemm", 128, 64, 32),
        tmp_path,
        num_warps=8,
        num_stages=2,
        const_strides={(0, 1): 1, (1, 1): 1, (2, 1): 1},
        aligned_inputs=(0, 1, 2),
    )
    assert info["has_mmac"], "Expected v_mmac/v_mfma matrix instruction in AMDGCN."
    _run_cpp(
        tmp_path,
        "mmac_gemm",
        render_gemm_cpp(_CFG, "mmac_gemm", m=128, n=64, k=128),
        dtk_root,
        check_ldd=True,
    )
