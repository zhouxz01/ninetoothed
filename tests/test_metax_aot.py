"""Pure C++ MACA AOT contract and concurrency tests for MetaX C500."""

import os
import subprocess
from pathlib import Path

import pytest

import ninetoothed as nt


def _add_layout(x, y, out):
    block = 256

    return x.tile((block,)), y.tile((block,)), out.tile((block,))


def _add_app(x, y, out):
    out = x + y  # noqa: F841


def _compile_and_run_cpp(tmp_path, cpp_source, extra_flags=()):
    maca = os.environ["MACA_PATH"]
    from ninetoothed.backends.materializers import metax_aot

    src_path = tmp_path / "main.cpp"
    exe_path = tmp_path / "test_bin"
    src_path.write_text(cpp_source, encoding="utf-8")
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O2",
            "-pthread",
            "-DNDEBUG",
            *extra_flags,
            f"-I{Path(metax_aot.__file__).parent}",
            f"-I{tmp_path}",
            f"-I{maca}/include",
            f"-I{maca}/include/mcr",
            str(src_path),
            f"-L{maca}/lib",
            "-lmcruntime",
            "-o",
            str(exe_path),
        ],
        check=True,
    )
    deps = subprocess.check_output(["ldd", str(exe_path)], text=True).lower()
    assert "libpython" not in deps and "libtorch" not in deps
    subprocess.run([str(exe_path)], check=True, timeout=30)


def _require_maca():
    if not os.environ.get("MACA_PATH"):
        pytest.skip("MACA toolchain required")

    import triton

    if triton.runtime.driver.active.get_current_target().backend != "maca":
        pytest.skip("MACA device required")


@pytest.mark.parametrize("y_stride", [None, 0, 1])
def test_metax_dynamic_and_specialized_aot(tmp_path, y_stride):
    _require_maca()
    from ninetoothed.backends.materializers import metax_aot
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
    specialized = y_stride is not None
    info = metax_aot.export_metax(
        artifact,
        tmp_path,
        const_strides={(1, 0): y_stride} if specialized else None,
        aligned_inputs=(0,) if specialized else (),
        divisible_by={(0, "sizes", 0): 16} if specialized else None,
    )
    assert info["warp_size"] == 64
    assert all(
        dtype == "i64" for name, dtype in info["signature"].items() if "_size_" in name
    )
    expected_constexpr = int("BLOCK" in info["signature"]) + int(specialized)
    assert list(info["signature"].values()).count("constexpr") == expected_constexpr

    cpp = r"""
#include "metax_aot.hpp"
#include <future>
#include <stdexcept>
#include <vector>

namespace ninetoothed::metax {
#include "dynamic_add.inc"
}

using namespace ninetoothed::metax;

void run_trial(int64_t n, int64_t step) {
  check(mcSetDevice(0), "mcSetDevice");
  mcStream_t stream = nullptr;
  check(mcStreamCreate(&stream), "mcStreamCreate");
  std::vector<uint16_t> host_in(n * step, 0x3f80);
  std::vector<uint16_t> host_out(n * step, 0);
  const size_t bytes = host_in.size() * sizeof(uint16_t);
  void* dev_in = nullptr;
  void* dev_out = nullptr;
  check(mcMalloc(&dev_in, bytes), "mcMalloc in");
  check(mcMalloc(&dev_out, bytes), "mcMalloc out");
  if (SPECIALIZED) {
    host_in[0] = 0x4000;
  }
  check(mcMemcpy(dev_in, host_in.data(), bytes, mcMemcpyHostToDevice), "H2D");
  check(mcMemset(dev_out, 0, bytes), "mcMemset");

  const int64_t y_step = SPECIALIZED ? Y_STRIDE : step;
  const View args[] = {
      {dev_in, &n, &step},
      {dev_in, &n, &y_step},
      {dev_out, &n, &step},
  };
  dynamic_add(args, (n + 255) / 256, stream);
  check(mcStreamSynchronize(stream), "mcStreamSynchronize");
  check(mcMemcpy(host_out.data(), dev_out, bytes, mcMemcpyDeviceToHost), "D2H");

  for (size_t i = 0; i < host_out.size(); ++i) {
    uint16_t expected = 0;
    if (i % static_cast<size_t>(step) == 0) {
      if (!SPECIALIZED) {
        expected = 0x4000;
      } else if (i == 0) {
        expected = 0x4080;
      } else {
        expected = (Y_STRIDE == 0) ? 0x4040 : 0x4000;
      }
    }
    if (host_out[i] != expected) {
      throw std::runtime_error("value mismatch");
    }
  }
  check(mcFree(dev_in), "mcFree in");
  check(mcFree(dev_out), "mcFree out");
  check(mcStreamDestroy(stream), "mcStreamDestroy");
}

int main() {
  const int64_t n1 = SPECIALIZED ? 1040 : 1027;
  const int64_t n2 = SPECIALIZED ? 256 : 257;
  auto worker = std::async(std::launch::async, run_trial, n1, 2);
  run_trial(n2, 1);
  worker.get();
  run_trial(n1, 2);
  return 0;
}
"""
    _compile_and_run_cpp(
        tmp_path,
        cpp,
        extra_flags=(
            f"-DSPECIALIZED={int(specialized)}",
            f"-DY_STRIDE={y_stride or 0}",
        ),
    )


def test_metax_contract_rejection(tmp_path):
    _require_maca()
    from ninetoothed.backends.materializers import metax_aot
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
    metax_aot.export_metax(
        artifact,
        tmp_path,
        const_strides={(0, 0): 1},
        aligned_inputs=(0,),
        divisible_by={(0, "sizes", 0): 16},
    )

    cpp = r"""
#include "metax_aot.hpp"
#include <stdexcept>

namespace ninetoothed::metax {
#include "checked_add.inc"
}

using namespace ninetoothed::metax;

int main() {
  int64_t n_ok = 32, n_bad = 30, st_ok = 1, st_bad = 2;
  alignas(16) uint16_t buf[64]{};
  auto expect_throw = [](auto fn) {
    bool threw = false;
    try {
      fn();
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    if (!threw) {
      throw std::runtime_error("expected invalid_argument");
    }
  };

  expect_throw([&] {
    const View args[] = {{buf + 1, &n_ok, &st_ok}, {buf, &n_ok, &st_ok}, {buf, &n_ok, &st_ok}};
    checked_add(args, 1, nullptr);
  });
  expect_throw([&] {
    const View args[] = {{buf, &n_bad, &st_ok}, {buf, &n_bad, &st_ok}, {buf, &n_bad, &st_ok}};
    checked_add(args, 1, nullptr);
  });
  expect_throw([&] {
    const View args[] = {{buf, &n_ok, &st_bad}, {buf, &n_ok, &st_ok}, {buf, &n_ok, &st_ok}};
    checked_add(args, 1, nullptr);
  });
  return 0;
}
"""
    _compile_and_run_cpp(tmp_path, cpp)


def test_metax_invalid_hints_rejected(tmp_path):
    _require_maca()
    from ninetoothed.backends.materializers import metax_aot
    from ninetoothed.compiler import lower

    specs = tuple(nt.Tensor(1, dtype=nt.bfloat16) for _ in range(3))
    artifact = lower(
        _add_layout,
        _add_app,
        specs,
        backend="triton",
        kernel_name="bad_hints",
        max_num_configs=1,
    )

    with pytest.raises(ValueError):
        metax_aot.export_metax(artifact, tmp_path, const_strides={(0, 0): 2})

    with pytest.raises(ValueError):
        metax_aot.export_metax(artifact, tmp_path, divisible_by={(0, "sizes", 0): 8})

    with pytest.raises(ValueError):
        metax_aot.export_metax(artifact, tmp_path, aligned_inputs=(9,))


def test_ptr_store_cumsum_dot_ieee_and_scalar_div16(tmp_path):
    """Verify ptr_store_program, masked load/store, cumsum, dot_ieee, and scalar div16."""
    recipe = tmp_path / "ptr_store_recipe.py"
    recipe.write_text(
        """
import ninetoothed.language as ntl


def ptr_layout(a, g, out, n_stride):
    return (a.tile((1,)), g.tile((1,)), out.tile((1,)), n_stride)


def ptr_app(a, g, out, n_stride):
    r16 = ntl.arange(0, 16)
    g_val = ntl.load(g.source.data_ptr() + r16, r16 < 16, 0.0).to(ntl.float32)
    gamma = ntl.cumsum(g_val, 0)
    tile = ntl.load(
        a.source.data_ptr() + r16[:, None] * n_stride + r16[None, :],
        (r16[:, None] < 16) & (r16[None, :] < 16),
        0.0,
    ).to(ntl.float32)
    prod = ntl.dot_ieee(tile, ntl.transpose(tile)) + gamma[:, None]
    ntl.store(
        out.source.data_ptr() + r16[:, None] * n_stride + r16[None, :],
        prod.to(ntl.bfloat16),
        (r16[:, None] < 16) & (r16[None, :] < 16),
    )
""".lstrip(),
        encoding="utf-8",
    )
    import importlib.util
    from ninetoothed.backends.materializers import metax_aot

    spec = importlib.util.spec_from_file_location("ptr_store_recipe", recipe)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    art = nt.compiler.lower(
        mod.ptr_layout,
        mod.ptr_app,
        [
            nt.Tensor(1, dtype=nt.bfloat16),
            nt.Tensor(1, dtype=nt.float32),
            nt.Tensor(1, dtype=nt.bfloat16),
            nt.Tensor(0, dtype=nt.int64),
        ],
        backend="triton",
        kernel_name="nt_test_ptr_store_div16",
        max_num_configs=1,
    )
    triton_src = next(iter(art.sources.values()))
    assert "tl.cumsum(" in triton_src
    assert 'input_precision="ieee"' in triton_src
    assert "tl.trans(" in triton_src
    assert "tl.store(" in triton_src
    assert "mask=" in triton_src

    res = metax_aot.export_metax(
        art,
        tmp_path,
        block=256,
        num_warps=4,
        num_stages=1,
        aligned_inputs=(0, 1, 2),
        divisible_by={3: 16},
    )
    inc = (tmp_path / "nt_test_ptr_store_div16.inc").read_text(encoding="utf-8")
    assert "*static_cast<const int64_t*>(views[3].data) % 16 != 0" in inc
    assert "unaligned input 0" in inc
    assert (tmp_path / "nt_test_ptr_store_div16.inc").exists()
