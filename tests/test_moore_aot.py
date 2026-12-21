"""Exercise the Moore Threads MUSA dynamic AOT ABI without a Python runtime."""

import os
import subprocess
from pathlib import Path

import pytest

import ninetoothed as nt
import ninetoothed.language as ntl
from ninetoothed.targets import default_platform_registry

_DEV_BUF_CPP = r"""
template <typename T>
struct DevBuf {
  T* ptr = nullptr;
  size_t count = 0;

  explicit DevBuf(size_t n) : count(n) {
    ninetoothed::moore::check(
        musaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T)),
        "musaMalloc");
  }
  ~DevBuf() {
    if (ptr) {
      (void)musaFree(ptr);
    }
  }
  void upload(const std::vector<T>& host) const {
    ninetoothed::moore::check(
        musaMemcpy(ptr, host.data(), count * sizeof(T), musaMemcpyHostToDevice),
        "upload");
  }
  void clear() const {
    ninetoothed::moore::check(musaMemset(ptr, 0, count * sizeof(T)), "clear");
  }
  std::vector<T> download() const {
    std::vector<T> host(count);
    ninetoothed::moore::check(
        musaMemcpy(host.data(), ptr, count * sizeof(T), musaMemcpyDeviceToHost),
        "download");
    return host;
  }
};
"""


def _add_layout(lhs, rhs, out):
    return tuple(tensor.tile((256,)) for tensor in (lhs, rhs, out))


def _add_app(lhs, rhs, out):
    out = lhs + rhs  # noqa: F841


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


def _compile_cpp(source_path, executable_path, musa_root, extra_flags=()):
    from ninetoothed.backends.materializers import moore_aot

    cmd = [
        "c++",
        "-std=c++17",
        "-O2",
        "-DNDEBUG",
        "-pthread",
        *extra_flags,
        f"-I{Path(moore_aot.__file__).parent}",
        f"-I{musa_root}/include",
        str(source_path),
        f"-L{musa_root}/lib",
        f"-Wl,-rpath,{musa_root}/lib",
        "-lmusa",
        "-lmusart",
        "-o",
        str(executable_path),
    ]
    subprocess.run(cmd, check=True)


def _lower_bf16_add(kernel_name):
    from ninetoothed.compiler import lower

    specs = tuple(nt.Tensor(1, dtype=nt.bfloat16) for _ in range(3))

    return lower(
        _add_layout,
        _add_app,
        specs,
        backend="triton",
        kernel_name=kernel_name,
        max_num_configs=1,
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
        _lower_bf16_add("dynamic_add"),
        tmp_path,
        num_warps=2,
        num_stages=1,
        const_strides={(1, 0): rhs_stride} if specialized else {},
        aligned_inputs=(0,) if specialized else (),
    )
    assert all(
        arg_type == "i64"
        for arg_name, arg_type in info["signature"].items()
        if "_size_" in arg_name
    )
    assert len(info["constants"]) == 1 + int(specialized)

    source = tmp_path / "main.cpp"
    source.write_text(
        '#include "moore_aot.hpp"\n'
        "#include <future>\n#include <vector>\n"
        'namespace ninetoothed::moore {\n#include "dynamic_add.inc"\n}\n'
        + _DEV_BUF_CPP
        + r"""
using namespace ninetoothed::moore;

void run_trial(int64_t length, int64_t stride) {
  check(musaSetDevice(0), "musaSetDevice");
  musaStream_t stream = nullptr;
  check(musaStreamCreate(&stream), "musaStreamCreate");

  const size_t total = static_cast<size_t>(length * stride);
  std::vector<uint16_t> host_in(total, 0x3f80);
  if (SPECIALIZED) host_in[0] = 0x4000;
  DevBuf<uint16_t> dev_in(total), dev_out(total);
  dev_in.upload(host_in);
  dev_out.clear();

  const int64_t rhs_stride = SPECIALIZED ? RHS_STRIDE : stride;
  const View views[] = {
      {dev_in.ptr, &length, &stride},
      {dev_in.ptr, &length, &rhs_stride},
      {dev_out.ptr, &length, &stride},
  };
  dynamic_add(views, static_cast<uint64_t>((length + 255) / 256), stream);
  check(musaStreamSynchronize(stream), "sync");

  const auto host_out = dev_out.download();
  for (size_t i = 0; i < host_out.size(); ++i) {
    uint16_t expected = 0;
    if (i % static_cast<size_t>(stride) == 0) {
      expected = SPECIALIZED
                     ? ((i == 0) ? 0x4080 : (RHS_STRIDE == 0 ? 0x4040 : 0x4000))
                     : 0x4000;
    }
    if (host_out[i] != expected) {
      throw std::runtime_error("value or padding mismatch");
    }
  }
  check(musaStreamDestroy(stream), "musaStreamDestroy");
}

int main() {
  auto worker = std::async(std::launch::async, run_trial, 1027, 2);
  run_trial(257, 1);
  worker.get();
  run_trial(1027, 2);
  return 0;
}
"""
    )

    executable = tmp_path / "test_dynamic_aot"
    _compile_cpp(
        source,
        executable,
        musa_root,
        extra_flags=(
            f"-DSPECIALIZED={int(specialized)}",
            f"-DRHS_STRIDE={rhs_stride or 0}",
        ),
    )
    deps = subprocess.check_output(["ldd", str(executable)], text=True).lower()
    assert "python" not in deps and "libtorch" not in deps
    subprocess.run([str(executable)], check=True, timeout=60)


def test_moore_launch_contracts(tmp_path):
    musa_root = _require_moore_musa()
    from ninetoothed.backends.materializers import moore_aot

    moore_aot.export_moore(
        _lower_bf16_add("checked_add"),
        tmp_path,
        num_warps=2,
        num_stages=1,
        const_strides={(1, 0): 0},
        aligned_inputs=(0,),
        divisible_by={(2, "sizes", 0): 16},
        constexpr_params={(0, "strides", 0): 1},
    )

    source = tmp_path / "contracts.cpp"
    source.write_text(
        r"""
#include "moore_aot.hpp"

namespace ninetoothed::moore {
#include "checked_add.inc"
}

int main() {
  using namespace ninetoothed::moore;
  alignas(16) unsigned char storage[32]{};
  int64_t length = 16, unit_stride = 1, zero_stride = 0;
  View views[] = {
      {storage, &length, &unit_stride},
      {storage, &length, &zero_stride},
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

  checked_add(views, 0, nullptr);
  views[0].data = storage + 2;
  if (!rejected()) return 1;
  views[0].data = storage;

  zero_stride = 1;
  if (!rejected()) return 2;
  zero_stride = 0;

  length = 17;
  if (!rejected()) return 3;
  length = 16;

  unit_stride = 2;
  return rejected() ? 0 : 4;
}
"""
    )

    executable = tmp_path / "contracts"
    _compile_cpp(source, executable, musa_root)
    subprocess.run([str(executable)], check=True, timeout=60)


def test_moore_null_context_launch(tmp_path):
    musa_root = _require_moore_musa()
    from ninetoothed.backends.materializers import moore_aot

    moore_aot.export_moore(
        _lower_bf16_add("null_ctx_add"), tmp_path, num_warps=2, num_stages=1
    )

    source = tmp_path / "null_ctx.cpp"
    source.write_text(
        '#include "moore_aot.hpp"\n'
        "#include <future>\n#include <vector>\n"
        'namespace ninetoothed::moore {\n#include "null_ctx_add.inc"\n}\n'
        + _DEV_BUF_CPP
        + r"""
int main() {
  using namespace ninetoothed::moore;
  check(musaSetDevice(0), "musaSetDevice");
  const int64_t length = 256, stride = 1;
  DevBuf<uint16_t> dev_in(length), dev_out(length);
  dev_in.upload(std::vector<uint16_t>(length, 0x3f80));
  dev_out.clear();

  // Launch from a fresh worker thread with no bound MUSA context.
  std::async(std::launch::async, [&] {
    const View views[] = {
        {dev_in.ptr, &length, &stride},
        {dev_in.ptr, &length, &stride},
        {dev_out.ptr, &length, &stride},
    };
    null_ctx_add(views, 1, nullptr);
    check(musaDeviceSynchronize(), "sync");
  }).get();

  for (uint16_t val : dev_out.download()) {
    if (val != 0x4000) return 1;
  }
  return 0;
}
"""
    )

    executable = tmp_path / "null_ctx"
    _compile_cpp(source, executable, musa_root)
    subprocess.run([str(executable)], check=True, timeout=60)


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

    source = tmp_path / "wmma_dot.cpp"
    source.write_text(
        '#include "moore_aot.hpp"\n'
        "#include <cmath>\n#include <vector>\n"
        'namespace ninetoothed::moore {\n#include "wmma_dot.inc"\n}\n'
        + _DEV_BUF_CPP
        + r"""
int main() {
  using namespace ninetoothed::moore;
  check(musaSetDevice(0), "musaSetDevice");
  const int64_t sizes[2] = {16, 16}, strides[2] = {16, 1};
  DevBuf<uint16_t> dev_a(256), dev_b(256);
  DevBuf<float> dev_c(256);
  dev_a.upload(std::vector<uint16_t>(256, 0x3f80));
  dev_b.upload(std::vector<uint16_t>(256, 0x3f80));
  dev_c.clear();

  const View views[] = {
      {dev_a.ptr, sizes, strides},
      {dev_b.ptr, sizes, strides},
      {dev_c.ptr, sizes, strides},
  };
  wmma_dot(views, 1, nullptr);
  check(musaDeviceSynchronize(), "sync");
  for (float value : dev_c.download()) {
    if (std::fabs(value - 16.0f) > 1e-3f) return 1;
  }
  return 0;
}
"""
    )

    executable = tmp_path / "wmma_dot"
    _compile_cpp(source, executable, musa_root)
    subprocess.run([str(executable)], check=True, timeout=60)
