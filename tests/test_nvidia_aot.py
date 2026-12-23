"""Exercise the NVIDIA sm_80+ Triton 3.6 dynamic AOT ABI without a Python runtime."""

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

_CFG = PlatformCppConfig(
    "ninetoothed::nvidia", "nvidia_aot.hpp", "cuda", "cudaStream_t"
)


def _require_nvidia_ampere_plus():
    cuda_root = (
        os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or "/usr/local/cuda"
    )

    if not Path(cuda_root, "include", "cuda.h").exists():
        pytest.skip("CUDA Toolkit headers required")

    import triton

    target = triton.runtime.driver.active.get_current_target()

    if target.backend != "cuda" or target.arch < 80 or target.warp_size != 32:
        pytest.skip("NVIDIA sm_80+ GPU required")

    return cuda_root


def _run_cpp(
    tmp_path, name, source_text, cuda_root, *, extra_flags=(), check_ldd=False
):
    lib_dir = Path(cuda_root, "lib64")

    if not lib_dir.exists():
        lib_dir = Path(cuda_root, "lib")

    source = tmp_path / f"{name}.cpp"
    source.write_text(source_text, encoding="utf-8")
    compile_and_run_cpp(
        source,
        tmp_path / name,
        include_dirs=(materializer_include_dir(), f"{cuda_root}/include"),
        lib_dirs=(lib_dir,),
        libs=("cuda", "cudart"),
        extra_flags=extra_flags,
        check_no_python=check_ldd,
    )


def test_nvidia_a100_platform_profile():
    profile = default_platform_registry().get("nvidia-a100")
    assert profile.compute_arch == "sm_80"
    assert profile.device_types == ("cuda",)
    assert "aot" in profile.backend_modes["triton"]
    assert "jit" in profile.backend_modes["triton"]


@pytest.mark.parametrize("rhs_stride", [None, 0, 1])
def test_nvidia_dynamic_aot(tmp_path, rhs_stride):
    cuda_root = _require_nvidia_ampere_plus()
    from ninetoothed.backends.materializers import nvidia_aot

    specialized = rhs_stride is not None
    info = nvidia_aot.export_nvidia(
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
        cuda_root,
        extra_flags=(
            f"-DSPECIALIZED={int(specialized)}",
            f"-DRHS_STRIDE={rhs_stride or 0}",
        ),
        check_ldd=True,
    )


def test_nvidia_launch_contracts(tmp_path):
    cuda_root = _require_nvidia_ampere_plus()
    from ninetoothed.backends.materializers import nvidia_aot

    nvidia_aot.export_nvidia(
        lower_bf16_add("checked_add"),
        tmp_path,
        num_warps=4,
        num_stages=1,
        const_strides={(1, 0): 0},
        aligned_inputs=(0,),
        divisible_by={(2, "sizes", 0): 16},
        constexpr_params={(0, "strides", 0): 1},
    )
    _run_cpp(
        tmp_path, "contracts", render_contracts_cpp(_CFG, "checked_add"), cuda_root
    )


def test_nvidia_null_context_launch(tmp_path):
    cuda_root = _require_nvidia_ampere_plus()
    from ninetoothed.backends.materializers import nvidia_aot

    nvidia_aot.export_nvidia(
        lower_bf16_add("null_ctx_add"), tmp_path, num_warps=4, num_stages=1
    )
    _run_cpp(
        tmp_path, "null_ctx", render_null_context_cpp(_CFG, "null_ctx_add"), cuda_root
    )


def test_nvidia_large_smem_mma_dot(tmp_path):
    cuda_root = _require_nvidia_ampere_plus()
    from ninetoothed.backends.materializers import nvidia_aot

    info = nvidia_aot.export_nvidia(
        lower_gemm("smem_gemm", 128, 128, 128),
        tmp_path,
        num_warps=8,
        num_stages=3,
        const_strides={(0, 1): 1, (1, 1): 1, (2, 1): 1},
        aligned_inputs=(0, 1, 2),
    )
    assert info["shared"] > 48 * 1024
    _run_cpp(
        tmp_path,
        "smem_gemm",
        render_gemm_cpp(_CFG, "smem_gemm", m=128, n=128, k=128),
        cuda_root,
        check_ldd=True,
    )
