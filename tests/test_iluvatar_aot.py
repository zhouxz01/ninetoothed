"""Exercise the Corex dynamic AOT ABI without a Python or PyTorch runtime."""

import os
import subprocess
from pathlib import Path

import pytest

import ninetoothed as nt


def _require_corex():
    corex = os.environ.get("CUDA_HOME")

    if not corex:
        pytest.skip("Corex toolchain required")

    import triton

    if triton.runtime.driver.active.get_current_target().warp_size != 64:
        pytest.skip("Corex device required")
    return corex


def layout(x, y, out):
    return tuple(t.tile((256,)) for t in (x, y, out))


def addition(x, y, out):
    out = x + y  # noqa: F841


@pytest.mark.parametrize("y_stride", [None, 0, 1])
def test_iluvatar_dynamic_aot(tmp_path, y_stride):
    corex = _require_corex()
    from ninetoothed.backends.materializers import iluvatar_aot
    from ninetoothed.compiler import lower

    specs = tuple(nt.Tensor(1, dtype=nt.bfloat16) for _ in range(3))
    artifact = lower(
        layout,
        addition,
        specs,
        backend="triton",
        kernel_name="add_bf16",
        max_num_configs=1,
    )
    const_strides = {(1, 0): y_stride} if y_stride is not None else None
    meta = iluvatar_aot.export_iluvatar(artifact, tmp_path, const_strides=const_strides)
    assert meta["warp_size"] == 64 and meta["bytes"] > 0

    (tmp_path / "main.cpp").write_text(
        r"""
#include <cstdint>
#include <future>
#include <vector>

#include "iluvatar_aot.hpp"

namespace ninetoothed::iluvatar {
#include "add_bf16.inc"
}

static void trial(int64_t n, int64_t stride) {
  using namespace ninetoothed::iluvatar;
  check(cudaSetDevice(0), "device");
  const int64_t guard = 256;
  const int64_t y_stride = SPECIALIZED ? Y_STRIDE : (stride == 2 ? 0 : 1);
  const int64_t x_len = n * stride + guard;
  const int64_t y_len = (y_stride ? n * y_stride : 1) + guard;
  const int64_t out_len = n + guard;

  std::vector<uint16_t> x_h(x_len, 0x3f80);  // 1.0 in bf16
  std::vector<uint16_t> y_h(y_len, 0x4000);  // 2.0 in bf16
  std::vector<uint16_t> out_h(out_len, 0xffff);
  void *x_d = nullptr, *y_d = nullptr, *out_d = nullptr;
  check(cudaMalloc(&x_d, x_len * 2), "malloc x");
  check(cudaMalloc(&y_d, y_len * 2), "malloc y");
  check(cudaMalloc(&out_d, out_len * 2), "malloc out");
  check(cudaMemcpy(x_d, x_h.data(), x_len * 2, cudaMemcpyHostToDevice), "copy x");
  check(cudaMemcpy(y_d, y_h.data(), y_len * 2, cudaMemcpyHostToDevice), "copy y");
  check(cudaMemcpy(out_d, out_h.data(), out_len * 2, cudaMemcpyHostToDevice), "copy out");

  const int64_t one = 1;
  const View views[] = {{x_d, &n, &stride}, {y_d, &n, &y_stride}, {out_d, &n, &one}};
  add_bf16(views, (n + 255) / 256, nullptr);
  check(cudaDeviceSynchronize(), "sync");
  check(cudaMemcpy(out_h.data(), out_d, out_len * 2, cudaMemcpyDeviceToHost), "read out");

  for (int64_t i = 0; i < n; ++i) {
    if (out_h[i] != 0x4040) {  // 3.0 in bf16
      std::exit(1);
    }
  }
  for (int64_t i = n; i < out_len; ++i) {
    if (out_h[i] != 0xffff) {
      std::exit(2);
    }
  }
  check(cudaFree(x_d), "free x");
  check(cudaFree(y_d), "free y");
  check(cudaFree(out_d), "free out");
}

int main() {
  auto concurrent = std::async(std::launch::async, trial, 1027, 2);
  trial(257, 1);
  concurrent.get();
  trial(1027, 2);
  return 0;
}
""",
        encoding="utf-8",
    )

    executable = tmp_path / "test"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O2",
            "-pthread",
            "-DNDEBUG",
            f"-DSPECIALIZED={int(y_stride is not None)}",
            f"-DY_STRIDE={y_stride or 0}",
            "-I" + str(Path(iluvatar_aot.__file__).parent),
            "-I" + corex + "/include",
            str(tmp_path / "main.cpp"),
            "-L" + corex + "/lib64",
            "-lcuda",
            "-lcudart",
            "-o",
            str(executable),
        ],
        check=True,
    )
    deps = subprocess.check_output(["ldd", str(executable)], text=True).lower()
    assert "python" not in deps and "libtorch" not in deps
    subprocess.run([str(executable)], check=True, timeout=60)


def test_iluvatar_launch_contracts(tmp_path):
    corex = _require_corex()
    from ninetoothed.backends.materializers import iluvatar_aot
    from ninetoothed.compiler import lower

    specs = tuple(nt.Tensor(1, dtype=nt.bfloat16) for _ in range(3))
    artifact = lower(
        layout,
        addition,
        specs,
        backend="triton",
        kernel_name="checked_add",
        max_num_configs=1,
    )
    iluvatar_aot.export_iluvatar(
        artifact,
        tmp_path,
        const_strides={(1, 0): 0},
        aligned_inputs=(0,),
        divisible_by={(2, "sizes", 0): 16},
    )
    source = tmp_path / "contracts.cpp"
    source.write_text(
        r"""
#include "iluvatar_aot.hpp"

namespace ninetoothed::iluvatar {
#include "checked_add.inc"
}

int main() {
  using namespace ninetoothed::iluvatar;
  alignas(16) unsigned char storage[32]{};
  int64_t n = 16, stride = 1, zero = 0;
  View views[] = {{storage, &n, &stride}, {storage, &n, &zero}, {storage, &n, &stride}};
  auto rejected = [&] {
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
  zero = 1;
  if (!rejected()) return 2;
  zero = 0;
  n = 17;
  return rejected() ? 0 : 3;
}
""",
        encoding="utf-8",
    )
    executable = tmp_path / "contracts"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-DNDEBUG",
            "-pthread",
            "-I" + str(Path(iluvatar_aot.__file__).parent),
            "-I" + corex + "/include",
            str(source),
            "-L" + corex + "/lib64",
            "-lcuda",
            "-lcudart",
            "-o",
            str(executable),
        ],
        check=True,
    )
    subprocess.run([str(executable)], check=True, timeout=60)


def test_iluvatar_null_context_launch(tmp_path):
    corex = _require_corex()
    from ninetoothed.backends.materializers import iluvatar_aot
    from ninetoothed.compiler import lower

    specs = tuple(nt.Tensor(1, dtype=nt.bfloat16) for _ in range(3))
    artifact = lower(
        layout,
        addition,
        specs,
        backend="triton",
        kernel_name="null_ctx_add",
        max_num_configs=1,
    )
    iluvatar_aot.export_iluvatar(artifact, tmp_path)
    source = tmp_path / "null_ctx.cpp"
    source.write_text(
        r"""
#include <cstdint>
#include <future>
#include <vector>

#include "iluvatar_aot.hpp"

namespace ninetoothed::iluvatar {
#include "null_ctx_add.inc"
}

int main() {
  using namespace ninetoothed::iluvatar;
  check(cudaSetDevice(0), "device");
  const int64_t n = 256, stride = 1;
  std::vector<uint16_t> ones(n, 0x3f80), out_h(n, 0);
  void *in_d = nullptr, *out_d = nullptr;
  const size_t bytes = n * sizeof(uint16_t);
  check(cudaMalloc(&in_d, bytes), "malloc in");
  check(cudaMalloc(&out_d, bytes), "malloc out");
  check(cudaMemcpy(in_d, ones.data(), bytes, cudaMemcpyHostToDevice), "upload");
  check(cudaMemset(out_d, 0, bytes), "clear");

  // Launch from a fresh thread without a bound CUDA context.
  auto fut = std::async(std::launch::async, [&] {
    const View views[] = {{in_d, &n, &stride}, {in_d, &n, &stride}, {out_d, &n, &stride}};
    null_ctx_add(views, 1, nullptr);
    check(cudaDeviceSynchronize(), "sync");
  });
  fut.get();

  check(cudaMemcpy(out_h.data(), out_d, bytes, cudaMemcpyDeviceToHost), "download");
  for (auto v : out_h) {
    if (v != 0x4000) return 1;
  }
  check(cudaFree(in_d), "free in");
  check(cudaFree(out_d), "free out");
  return 0;
}
""",
        encoding="utf-8",
    )
    executable = tmp_path / "null_ctx"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O2",
            "-DNDEBUG",
            "-pthread",
            "-I" + str(Path(iluvatar_aot.__file__).parent),
            "-I" + corex + "/include",
            str(source),
            "-L" + corex + "/lib64",
            "-lcuda",
            "-lcudart",
            "-o",
            str(executable),
        ],
        check=True,
    )
    subprocess.run([str(executable)], check=True, timeout=60)
