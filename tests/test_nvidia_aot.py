"""Exercise the NVIDIA sm_80+ Triton 3.6 dynamic AOT ABI without a Python runtime."""

import os
import subprocess
from pathlib import Path

import pytest

import ninetoothed as nt
import ninetoothed.language as ntl
from ninetoothed.targets import default_platform_registry


def _add_layout(lhs, rhs, out):
    return tuple(tensor.tile((256,)) for tensor in (lhs, rhs, out))


def _add_app(lhs, rhs, out):
    out = lhs + rhs  # noqa: F841


def _gemm_layout(lhs, rhs, out):
    result = out.tile((128, 128))
    lhs_tiles = lhs.tile((128, 128)).tile((1, -1)).expand((-1, result.shape[1]))
    lhs_tiles.dtype = lhs_tiles.dtype.squeeze(0)
    rhs_tiles = rhs.tile((128, 128)).tile((-1, 1)).expand((result.shape[0], -1))
    rhs_tiles.dtype = rhs_tiles.dtype.squeeze(1)

    return lhs_tiles, rhs_tiles, result


def _gemm_app(lhs_tiles, rhs_tiles, out):
    acc = ntl.zeros(out.shape, dtype=ntl.float32)

    for k_idx in range(lhs_tiles.shape[0]):
        acc += ntl.dot(lhs_tiles[k_idx], rhs_tiles[k_idx])

    out = acc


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


def _compile_cpp(source_path, executable_path, cuda_root, extra_flags=()):
    from ninetoothed.backends.materializers import nvidia_aot

    lib_dir = Path(cuda_root, "lib64")

    if not lib_dir.exists():
        lib_dir = Path(cuda_root, "lib")

    cmd = [
        "c++",
        "-std=c++17",
        "-O2",
        "-DNDEBUG",
        "-pthread",
        *extra_flags,
        f"-I{Path(nvidia_aot.__file__).parent}",
        f"-I{cuda_root}/include",
        str(source_path),
        f"-L{lib_dir}",
        f"-Wl,-rpath,{lib_dir}",
        "-lcuda",
        "-lcudart",
        "-o",
        str(executable_path),
    ]
    subprocess.run(cmd, check=True)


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
    from ninetoothed.compiler import lower

    specs = tuple(nt.Tensor(1, dtype=nt.bfloat16) for _ in range(3))
    artifact = lower(
        _add_layout,
        _add_app,
        specs,
        backend="triton",
        kernel_name="dynamic_add",
        max_num_configs=1,
    )
    specialized = rhs_stride is not None
    info = nvidia_aot.export_nvidia(
        artifact,
        tmp_path,
        num_warps=4,
        num_stages=1,
        const_strides={(1, 0): rhs_stride} if specialized else {},
        aligned_inputs=(0, 2) if specialized else (),
    )
    assert all(
        arg_type == "i64"
        for arg_name, arg_type in info["signature"].items()
        if "_size_" in arg_name
    )
    assert len(info["constants"]) == 1 + int(specialized)

    source = tmp_path / "main.cpp"
    source.write_text(
        r"""
#include "nvidia_aot.hpp"

#include <future>
#include <vector>

namespace ninetoothed::nvidia {
#include "dynamic_add.inc"
}

using namespace ninetoothed::nvidia;

void run_trial(int64_t length, int64_t stride) {
  check(cudaSetDevice(0), "cudaSetDevice");
  cudaStream_t stream = nullptr;
  check(cudaStreamCreate(&stream), "cudaStreamCreate");

  const size_t total = static_cast<size_t>(length * stride);
  const size_t capacity = total + 64;
  std::vector<uint16_t> host_in(capacity, 0x3f80);
  std::vector<uint16_t> host_out(capacity, 0xffff);
  const size_t bytes = capacity * sizeof(uint16_t);

  void* dev_in = nullptr;
  void* dev_out = nullptr;
  check(cudaMalloc(&dev_in, bytes), "cudaMalloc in");
  check(cudaMalloc(&dev_out, bytes), "cudaMalloc out");
  if (SPECIALIZED) {
    host_in[0] = 0x4000;
  }
  check(cudaMemcpy(dev_in, host_in.data(), bytes, cudaMemcpyHostToDevice),
        "upload");
  check(cudaMemcpy(dev_out, host_out.data(), bytes, cudaMemcpyHostToDevice),
        "init guard");

  const int64_t rhs_stride = SPECIALIZED ? RHS_STRIDE : stride;
  const View views[] = {
      {dev_in, &length, &stride},
      {dev_in, &length, &rhs_stride},
      {dev_out, &length, &stride},
  };
  dynamic_add(views, static_cast<uint64_t>((length + 255) / 256), stream);
  check(cudaStreamSynchronize(stream), "sync");
  check(cudaMemcpy(host_out.data(), dev_out, bytes, cudaMemcpyDeviceToHost),
        "download");

  for (size_t i = 0; i < capacity; ++i) {
    uint16_t expected = 0xffff;
    if (i < total && i % static_cast<size_t>(stride) == 0) {
      if (SPECIALIZED) {
        expected = (i == 0) ? 0x4080 : (RHS_STRIDE == 0 ? 0x4040 : 0x4000);
      } else {
        expected = 0x4000;
      }
    }
    if (host_out[i] != expected) {
      throw std::runtime_error("value or guard mismatch");
    }
  }

  check(cudaFree(dev_in), "cudaFree in");
  check(cudaFree(dev_out), "cudaFree out");
  check(cudaStreamDestroy(stream), "cudaStreamDestroy");
}

int main() {
  auto worker = std::async(std::launch::async, run_trial, 1027, 2);
  run_trial(257, 1);
  worker.get();
  run_trial(2053, 2);
  return 0;
}
"""
    )

    executable = tmp_path / "test_dynamic_aot"
    _compile_cpp(
        source,
        executable,
        cuda_root,
        extra_flags=(
            f"-DSPECIALIZED={int(specialized)}",
            f"-DRHS_STRIDE={rhs_stride or 0}",
        ),
    )
    deps = subprocess.check_output(["ldd", str(executable)], text=True).lower()
    assert "python" not in deps and "libtorch" not in deps
    subprocess.run([str(executable)], check=True, timeout=60)


def test_nvidia_launch_contracts(tmp_path):
    cuda_root = _require_nvidia_ampere_plus()
    from ninetoothed.backends.materializers import nvidia_aot
    from ninetoothed.compiler import lower

    specs = tuple(nt.Tensor(1, dtype=nt.bfloat16) for _ in range(3))
    artifact = lower(
        _add_layout,
        _add_app,
        specs,
        backend="triton",
        kernel_name="checked_add",
        max_num_configs=1,
    )
    nvidia_aot.export_nvidia(
        artifact,
        tmp_path,
        num_warps=4,
        num_stages=1,
        const_strides={(1, 0): 0},
        aligned_inputs=(0,),
        divisible_by={(2, "sizes", 0): 16},
        constexpr_params={(0, "strides", 0): 1},
    )

    source = tmp_path / "contracts.cpp"
    source.write_text(
        r"""
#include "nvidia_aot.hpp"

namespace ninetoothed::nvidia {
#include "checked_add.inc"
}

int main() {
  using namespace ninetoothed::nvidia;
  alignas(16) unsigned char storage[32]{};
  int64_t length = 16;
  int64_t unit_stride = 1;
  int64_t zero_stride = 0;
  View views[] = {
      {storage, &length, &unit_stride},
      {storage + 2, &length, &zero_stride},
      {storage, &length, &unit_stride},
  };

  auto rejected = [&]() {
    try {
      checked_add(views, 0, nullptr);
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };

  // Input 1 is not in aligned_inputs, so storage + 2 must pass with zero grid.
  checked_add(views, 0, nullptr);

  // Unaligned input 0 must be rejected.
  views[0].data = storage + 2;
  if (!rejected()) return 1;
  views[0].data = storage;

  // Non-zero constant stride on input 1 must be rejected.
  zero_stride = 1;
  if (!rejected()) return 2;
  zero_stride = 0;

  // Non-divisible size on output must be rejected.
  length = 17;
  if (!rejected()) return 3;
  length = 16;

  // Mismatched constexpr stride on input 0 must be rejected.
  unit_stride = 2;
  return rejected() ? 0 : 4;
}
"""
    )

    executable = tmp_path / "contracts"
    _compile_cpp(source, executable, cuda_root)
    subprocess.run([str(executable)], check=True, timeout=60)


def test_nvidia_null_context_launch(tmp_path):
    cuda_root = _require_nvidia_ampere_plus()
    from ninetoothed.backends.materializers import nvidia_aot
    from ninetoothed.compiler import lower

    specs = tuple(nt.Tensor(1, dtype=nt.bfloat16) for _ in range(3))
    artifact = lower(
        _add_layout,
        _add_app,
        specs,
        backend="triton",
        kernel_name="null_ctx_add",
        max_num_configs=1,
    )
    nvidia_aot.export_nvidia(artifact, tmp_path, num_warps=4, num_stages=1)

    source = tmp_path / "null_ctx.cpp"
    source.write_text(
        r"""
#include "nvidia_aot.hpp"

#include <future>
#include <vector>

namespace ninetoothed::nvidia {
#include "null_ctx_add.inc"
}

int main() {
  using namespace ninetoothed::nvidia;
  check(cudaSetDevice(0), "cudaSetDevice");
  const int64_t length = 256;
  const int64_t stride = 1;
  const size_t bytes = static_cast<size_t>(length) * sizeof(uint16_t);
  std::vector<uint16_t> host_in(length, 0x3f80);
  std::vector<uint16_t> host_out(length, 0);

  void* dev_in = nullptr;
  void* dev_out = nullptr;
  check(cudaMalloc(&dev_in, bytes), "cudaMalloc in");
  check(cudaMalloc(&dev_out, bytes), "cudaMalloc out");
  check(cudaMemcpy(dev_in, host_in.data(), bytes, cudaMemcpyHostToDevice),
        "upload");
  check(cudaMemset(dev_out, 0, bytes), "clear");

  // Launch from a fresh OS thread with no bound CUcontext.
  auto worker = std::async(std::launch::async, [&] {
    const View views[] = {
        {dev_in, &length, &stride},
        {dev_in, &length, &stride},
        {dev_out, &length, &stride},
    };
    null_ctx_add(views, 1, nullptr);
    check(cudaDeviceSynchronize(), "sync");
  });
  worker.get();

  check(cudaMemcpy(host_out.data(), dev_out, bytes, cudaMemcpyDeviceToHost),
        "download");
  for (uint16_t val : host_out) {
    if (val != 0x4000) return 1;
  }

  check(cudaFree(dev_in), "cudaFree in");
  check(cudaFree(dev_out), "cudaFree out");
  return 0;
}
"""
    )

    executable = tmp_path / "null_ctx"
    _compile_cpp(source, executable, cuda_root)
    subprocess.run([str(executable)], check=True, timeout=60)


def test_nvidia_large_smem_mma_dot(tmp_path):
    cuda_root = _require_nvidia_ampere_plus()
    from ninetoothed.backends.materializers import nvidia_aot
    from ninetoothed.compiler import lower

    specs = (
        nt.Tensor(2, dtype=nt.bfloat16, other=0),
        nt.Tensor(2, dtype=nt.bfloat16, other=0),
        nt.Tensor(2, dtype=nt.float32, other=0),
    )
    artifact = lower(
        _gemm_layout,
        _gemm_app,
        specs,
        backend="triton",
        kernel_name="smem_gemm",
        max_num_configs=1,
    )
    info = nvidia_aot.export_nvidia(
        artifact,
        tmp_path,
        num_warps=8,
        num_stages=3,
        const_strides={(0, 1): 1, (1, 1): 1, (2, 1): 1},
        aligned_inputs=(0, 1, 2),
    )
    assert info["shared"] > 48 * 1024

    source = tmp_path / "smem_gemm.cpp"
    source.write_text(
        r"""
#include "nvidia_aot.hpp"

#include <cmath>
#include <vector>

namespace ninetoothed::nvidia {
#include "smem_gemm.inc"
}

int main() {
  using namespace ninetoothed::nvidia;
  check(cudaSetDevice(0), "cudaSetDevice");
  const int64_t a_sizes[2] = {128, 128};
  const int64_t a_strides[2] = {128, 1};
  const int64_t b_sizes[2] = {128, 128};
  const int64_t b_strides[2] = {128, 1};
  const int64_t c_sizes[2] = {128, 128};
  const int64_t c_strides[2] = {128, 1};
  std::vector<uint16_t> ones_a(128 * 128, 0x3f80);
  std::vector<uint16_t> ones_b(128 * 128, 0x3f80);
  std::vector<float> out_host(128 * 128, 0.0f);

  void* dev_a = nullptr;
  void* dev_b = nullptr;
  void* dev_c = nullptr;
  check(cudaMalloc(&dev_a, ones_a.size() * sizeof(uint16_t)), "malloc a");
  check(cudaMalloc(&dev_b, ones_b.size() * sizeof(uint16_t)), "malloc b");
  check(cudaMalloc(&dev_c, out_host.size() * sizeof(float)), "malloc c");
  check(cudaMemcpy(dev_a, ones_a.data(), ones_a.size() * sizeof(uint16_t),
                   cudaMemcpyHostToDevice),
        "copy a");
  check(cudaMemcpy(dev_b, ones_b.data(), ones_b.size() * sizeof(uint16_t),
                   cudaMemcpyHostToDevice),
        "copy b");
  check(cudaMemset(dev_c, 0, out_host.size() * sizeof(float)), "clear c");

  const View views[] = {
      {dev_a, a_sizes, a_strides},
      {dev_b, b_sizes, b_strides},
      {dev_c, c_sizes, c_strides},
  };
  smem_gemm(views, 1, nullptr);
  check(cudaDeviceSynchronize(), "sync");
  check(cudaMemcpy(out_host.data(), dev_c, out_host.size() * sizeof(float),
                   cudaMemcpyDeviceToHost),
        "download");

  for (float value : out_host) {
    if (std::fabs(value - 128.0f) > 1e-3f) return 1;
  }

  check(cudaFree(dev_a), "free a");
  check(cudaFree(dev_b), "free b");
  check(cudaFree(dev_c), "free c");
  return 0;
}
"""
    )

    executable = tmp_path / "smem_gemm"
    _compile_cpp(source, executable, cuda_root)
    deps = subprocess.check_output(["ldd", str(executable)], text=True).lower()
    assert "python" not in deps and "libtorch" not in deps
    subprocess.run([str(executable)], check=True, timeout=60)
