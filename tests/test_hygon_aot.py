"""Exercise the Hygon DCU (gfx9xx) Triton 3.1 dynamic HIP AOT ABI without Python."""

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
    result = out.tile((128, 64))
    lhs_tiles = lhs.tile((128, 32)).tile((1, -1)).expand((-1, result.shape[1]))
    lhs_tiles.dtype = lhs_tiles.dtype.squeeze(0)
    rhs_tiles = rhs.tile((32, 64)).tile((-1, 1)).expand((result.shape[0], -1))
    rhs_tiles.dtype = rhs_tiles.dtype.squeeze(1)

    return lhs_tiles, rhs_tiles, result


def _gemm_app(lhs_tiles, rhs_tiles, out):
    acc = ntl.zeros(out.shape, dtype=ntl.float32)

    for k_idx in range(lhs_tiles.shape[0]):
        acc += ntl.dot(lhs_tiles[k_idx], rhs_tiles[k_idx])

    out = acc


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


def _compile_cpp(source_path, executable_path, dtk_root, extra_flags=()):
    from ninetoothed.backends.materializers import hygon_aot

    lib_dir = Path(dtk_root, "lib")

    if not (lib_dir / "libamdhip64.so").exists():
        lib_dir = Path(dtk_root, "lib64")

    cmd = [
        "c++",
        "-std=c++17",
        "-O2",
        "-DNDEBUG",
        "-pthread",
        *extra_flags,
        f"-I{Path(hygon_aot.__file__).parent}",
        f"-I{dtk_root}/include",
        str(source_path),
        f"-L{lib_dir}",
        f"-Wl,-rpath,{lib_dir}",
        "-lamdhip64",
        "-o",
        str(executable_path),
    ]
    subprocess.run(cmd, check=True)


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
    info = hygon_aot.export_hygon(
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
#include "hygon_aot.hpp"

#include <future>
#include <vector>

namespace ninetoothed::hygon {
#include "dynamic_add.inc"
}

using namespace ninetoothed::hygon;

void run_trial(int64_t length, int64_t stride) {
  check(hipSetDevice(0), "hipSetDevice");
  hipStream_t stream = nullptr;
  check(hipStreamCreate(&stream), "hipStreamCreate");

  const size_t total = static_cast<size_t>(length * stride);
  const size_t capacity = total + 64;
  std::vector<uint16_t> host_in(capacity, 0x3f80);
  std::vector<uint16_t> host_out(capacity, 0xffff);
  const size_t bytes = capacity * sizeof(uint16_t);

  void* dev_in = nullptr;
  void* dev_out = nullptr;
  check(hipMalloc(&dev_in, bytes), "hipMalloc in");
  check(hipMalloc(&dev_out, bytes), "hipMalloc out");
  if (SPECIALIZED) {
    host_in[0] = 0x4000;
  }
  check(hipMemcpy(dev_in, host_in.data(), bytes, hipMemcpyHostToDevice),
        "upload");
  check(hipMemcpy(dev_out, host_out.data(), bytes, hipMemcpyHostToDevice),
        "init guard");

  const int64_t rhs_stride = SPECIALIZED ? RHS_STRIDE : stride;
  const View views[] = {
      {dev_in, &length, &stride},
      {dev_in, &length, &rhs_stride},
      {dev_out, &length, &stride},
  };
  dynamic_add(views, static_cast<uint64_t>((length + 255) / 256), stream);
  check(hipStreamSynchronize(stream), "sync");
  check(hipMemcpy(host_out.data(), dev_out, bytes, hipMemcpyDeviceToHost),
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

  check(hipFree(dev_in), "hipFree in");
  check(hipFree(dev_out), "hipFree out");
  check(hipStreamDestroy(stream), "hipStreamDestroy");
}

int main() {
  auto worker = std::async(std::launch::async, run_trial, 1027, 2);
  run_trial(257, 1);
  worker.get();
  run_trial(2053, 2);
  return 0;
}
""",
        encoding="utf-8",
    )

    executable = tmp_path / "test_dynamic_aot"
    _compile_cpp(
        source,
        executable,
        dtk_root,
        extra_flags=(
            f"-DSPECIALIZED={int(specialized)}",
            f"-DRHS_STRIDE={rhs_stride or 0}",
        ),
    )
    deps = subprocess.check_output(["ldd", str(executable)], text=True).lower()
    assert "python" not in deps and "libtorch" not in deps
    subprocess.run([str(executable)], check=True, timeout=60)


def test_hygon_launch_contracts(tmp_path):
    dtk_root = _require_hygon_dcu()
    from ninetoothed.backends.materializers import hygon_aot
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
    hygon_aot.export_hygon(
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
#include "hygon_aot.hpp"

namespace ninetoothed::hygon {
#include "checked_add.inc"
}

int main() {
  using namespace ninetoothed::hygon;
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
""",
        encoding="utf-8",
    )

    executable = tmp_path / "contracts"
    _compile_cpp(source, executable, dtk_root)
    subprocess.run([str(executable)], check=True, timeout=60)


def test_hygon_null_context_launch(tmp_path):
    dtk_root = _require_hygon_dcu()
    from ninetoothed.backends.materializers import hygon_aot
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
    hygon_aot.export_hygon(artifact, tmp_path, num_warps=4, num_stages=1)

    source = tmp_path / "null_ctx.cpp"
    source.write_text(
        r"""
#include "hygon_aot.hpp"

#include <future>
#include <vector>

namespace ninetoothed::hygon {
#include "null_ctx_add.inc"
}

int main() {
  using namespace ninetoothed::hygon;
  check(hipSetDevice(0), "hipSetDevice");
  const int64_t length = 256;
  const int64_t stride = 1;
  const size_t bytes = static_cast<size_t>(length) * sizeof(uint16_t);
  std::vector<uint16_t> host_in(length, 0x3f80);
  std::vector<uint16_t> host_out(length, 0);

  void* dev_in = nullptr;
  void* dev_out = nullptr;
  check(hipMalloc(&dev_in, bytes), "hipMalloc in");
  check(hipMalloc(&dev_out, bytes), "hipMalloc out");
  check(hipMemcpy(dev_in, host_in.data(), bytes, hipMemcpyHostToDevice),
        "upload");
  check(hipMemset(dev_out, 0, bytes), "clear");

  // Launch from a fresh OS thread with no bound HIP context.
  auto worker = std::async(std::launch::async, [&] {
    const View views[] = {
        {dev_in, &length, &stride},
        {dev_in, &length, &stride},
        {dev_out, &length, &stride},
    };
    null_ctx_add(views, 1, nullptr);
    check(hipDeviceSynchronize(), "sync");
  });
  worker.get();

  check(hipMemcpy(host_out.data(), dev_out, bytes, hipMemcpyDeviceToHost),
        "download");
  for (uint16_t val : host_out) {
    if (val != 0x4000) return 1;
  }

  check(hipFree(dev_in), "hipFree in");
  check(hipFree(dev_out), "hipFree out");
  return 0;
}
""",
        encoding="utf-8",
    )

    executable = tmp_path / "null_ctx"
    _compile_cpp(source, executable, dtk_root)
    subprocess.run([str(executable)], check=True, timeout=60)


def test_hygon_mmac_dot(tmp_path):
    dtk_root = _require_hygon_dcu()
    from ninetoothed.backends.materializers import hygon_aot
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
        kernel_name="mmac_gemm",
        max_num_configs=1,
    )
    info = hygon_aot.export_hygon(
        artifact,
        tmp_path,
        num_warps=8,
        num_stages=2,
        const_strides={(0, 1): 1, (1, 1): 1, (2, 1): 1},
        aligned_inputs=(0, 1, 2),
    )
    assert info["has_mmac"], "Expected v_mmac/v_mfma matrix instruction in AMDGCN."

    source = tmp_path / "mmac_gemm.cpp"
    source.write_text(
        r"""
#include "hygon_aot.hpp"

#include <cmath>
#include <vector>

namespace ninetoothed::hygon {
#include "mmac_gemm.inc"
}

int main() {
  using namespace ninetoothed::hygon;
  check(hipSetDevice(0), "hipSetDevice");
  const int64_t a_sizes[2] = {128, 128};
  const int64_t a_strides[2] = {128, 1};
  const int64_t b_sizes[2] = {128, 64};
  const int64_t b_strides[2] = {64, 1};
  const int64_t c_sizes[2] = {128, 64};
  const int64_t c_strides[2] = {64, 1};
  std::vector<uint16_t> ones_a(128 * 128, 0x3f80);
  std::vector<uint16_t> ones_b(128 * 64, 0x3f80);
  std::vector<float> out_host(128 * 64, 0.0f);

  void* dev_a = nullptr;
  void* dev_b = nullptr;
  void* dev_c = nullptr;
  check(hipMalloc(&dev_a, ones_a.size() * sizeof(uint16_t)), "malloc a");
  check(hipMalloc(&dev_b, ones_b.size() * sizeof(uint16_t)), "malloc b");
  check(hipMalloc(&dev_c, out_host.size() * sizeof(float)), "malloc c");
  check(hipMemcpy(dev_a, ones_a.data(), ones_a.size() * sizeof(uint16_t),
                  hipMemcpyHostToDevice),
        "copy a");
  check(hipMemcpy(dev_b, ones_b.data(), ones_b.size() * sizeof(uint16_t),
                  hipMemcpyHostToDevice),
        "copy b");
  check(hipMemset(dev_c, 0, out_host.size() * sizeof(float)), "clear c");

  const View views[] = {
      {dev_a, a_sizes, a_strides},
      {dev_b, b_sizes, b_strides},
      {dev_c, c_sizes, c_strides},
  };
  mmac_gemm(views, 1, nullptr);
  check(hipDeviceSynchronize(), "sync");
  check(hipMemcpy(out_host.data(), dev_c, out_host.size() * sizeof(float),
                  hipMemcpyDeviceToHost),
        "download");

  for (float value : out_host) {
    if (std::fabs(value - 128.0f) > 1e-3f) return 1;
  }

  check(hipFree(dev_a), "free a");
  check(hipFree(dev_b), "free b");
  check(hipFree(dev_c), "free c");
  return 0;
}
""",
        encoding="utf-8",
    )

    executable = tmp_path / "mmac_gemm"
    _compile_cpp(source, executable, dtk_root)
    deps = subprocess.check_output(["ldd", str(executable)], text=True).lower()
    assert "python" not in deps and "libtorch" not in deps
    subprocess.run([str(executable)], check=True, timeout=60)
