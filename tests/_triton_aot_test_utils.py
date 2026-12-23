"""Shared DSL fixtures and C++ harnesses for native Triton AOT tests."""

import subprocess
from dataclasses import dataclass
from pathlib import Path

import ninetoothed as nt
import ninetoothed.language as ntl


@dataclass(frozen=True)
class PlatformCppConfig:
    """Native runtime C++ names for a Triton AOT backend."""

    namespace: str
    header: str
    api: str
    stream_type: str


def add_layout(lhs, rhs, out):
    """Tile 1-D inputs into 256-element blocks."""
    return tuple(tensor.tile((256,)) for tensor in (lhs, rhs, out))


def add_app(lhs, rhs, out):
    """Add two tiles elementwise."""
    out = lhs + rhs  # noqa: F841


def gemm_layout(block_m, block_n, block_k):
    """Return a 2-D tiled GEMM arrangement for the given block sizes."""

    def _layout(lhs, rhs, out):
        result = out.tile((block_m, block_n))
        lhs_tiles = (
            lhs.tile((block_m, block_k)).tile((1, -1)).expand((-1, result.shape[1]))
        )
        lhs_tiles.dtype = lhs_tiles.dtype.squeeze(0)
        rhs_tiles = (
            rhs.tile((block_k, block_n)).tile((-1, 1)).expand((result.shape[0], -1))
        )
        rhs_tiles.dtype = rhs_tiles.dtype.squeeze(1)

        return lhs_tiles, rhs_tiles, result

    return _layout


def gemm_app(lhs_tiles, rhs_tiles, out):
    """Accumulate tiled matrix products in float32."""
    acc = ntl.zeros(out.shape, dtype=ntl.float32)

    for k_idx in range(lhs_tiles.shape[0]):
        acc += ntl.dot(lhs_tiles[k_idx], rhs_tiles[k_idx])

    out = acc  # noqa: F841


def lower_bf16_add(kernel_name):
    """Lower the canonical 1-D BF16 addition kernel to Triton."""
    from ninetoothed.compiler import lower

    specs = tuple(nt.Tensor(1, dtype=nt.bfloat16) for _ in range(3))

    return lower(
        add_layout,
        add_app,
        specs,
        backend="triton",
        kernel_name=kernel_name,
        max_num_configs=1,
    )


def lower_gemm(kernel_name, block_m, block_n, block_k):
    """Lower a BF16xBF16->FP32 GEMM kernel to Triton."""
    from ninetoothed.compiler import lower

    specs = (
        nt.Tensor(2, dtype=nt.bfloat16, other=0),
        nt.Tensor(2, dtype=nt.bfloat16, other=0),
        nt.Tensor(2, dtype=nt.float32, other=0),
    )

    return lower(
        gemm_layout(block_m, block_n, block_k),
        gemm_app,
        specs,
        backend="triton",
        kernel_name=kernel_name,
        max_num_configs=1,
    )


def assert_dynamic_add_metadata(
    info, *, specialized, report_compile_signature=False, warp_size=None
):
    """Validate exported metadata for the 1-D BF16 dynamic addition kernel."""
    if warp_size is not None:
        assert info["warp_size"] == warp_size

    assert all(
        arg_type == "i64"
        for arg_name, arg_type in info["signature"].items()
        if "_size_" in arg_name
    )

    if report_compile_signature:
        expected_constexpr = int("BLOCK" in info["signature"]) + int(specialized)
        assert list(info["signature"].values()).count("constexpr") == expected_constexpr
    else:
        assert len(info["constants"]) == 1 + int(specialized)


def compile_and_run_cpp(
    source_path,
    executable_path,
    *,
    include_dirs,
    lib_dirs,
    libs,
    extra_flags=(),
    check_no_python=False,
    timeout=60,
):
    """Compile a standalone C++17 AOT test binary and execute it."""
    cmd = [
        "c++",
        "-std=c++17",
        "-O2",
        "-DNDEBUG",
        "-pthread",
        *extra_flags,
        *(f"-I{directory}" for directory in include_dirs),
        str(source_path),
    ]

    for lib_dir in lib_dirs:
        cmd.extend((f"-L{lib_dir}", f"-Wl,-rpath,{lib_dir}"))

    cmd.extend(f"-l{lib}" for lib in libs)
    cmd.extend(("-o", str(executable_path)))
    subprocess.run(cmd, check=True)

    if check_no_python:
        deps = subprocess.check_output(["ldd", str(executable_path)], text=True).lower()
        assert "python" not in deps and "libtorch" not in deps

    subprocess.run([str(executable_path)], check=True, timeout=timeout)


def materializer_include_dir():
    """Return the directory containing `*_aot.hpp` headers."""
    from ninetoothed.backends import materializers

    return Path(materializers.__file__).parent


def render_dev_buf_cpp(cfg):
    """Render an RAII device buffer helper for the target runtime API."""
    api = cfg.api
    ns = cfg.namespace

    return f"""
template <typename T>
struct DevBuf {{
  T* ptr = nullptr;
  size_t count = 0;

  explicit DevBuf(size_t n) : count(n) {{
    {ns}::check(
        {api}Malloc(reinterpret_cast<void**>(&ptr), n * sizeof(T)),
        "{api}Malloc");
  }}
  ~DevBuf() {{
    if (ptr) {{
      (void){api}Free(ptr);
    }}
  }}
  void upload(const std::vector<T>& host) const {{
    {ns}::check(
        {api}Memcpy(ptr, host.data(), count * sizeof(T), {api}MemcpyHostToDevice),
        "upload");
  }}
  void clear() const {{
    {ns}::check({api}Memset(ptr, 0, count * sizeof(T)), "clear");
  }}
  std::vector<T> download() const {{
    std::vector<T> host(count);
    {ns}::check(
        {api}Memcpy(host.data(), ptr, count * sizeof(T), {api}MemcpyDeviceToHost),
        "download");
    return host;
  }}
}};
"""


def render_dynamic_add_cpp(
    cfg,
    kernel_name,
    *,
    n1=1027,
    n2=257,
    n3=2053,
    specialized_n1=None,
    specialized_n2=None,
    guard=64,
):
    """Render a multi-threaded C++ test exercising dynamic and specialized strides."""
    api = cfg.api
    ns = cfg.namespace
    spec_n1 = n1 if specialized_n1 is None else specialized_n1
    spec_n2 = n2 if specialized_n2 is None else specialized_n2

    return (
        f'#include "{cfg.header}"\n'
        "#include <future>\n#include <stdexcept>\n#include <vector>\n"
        f'namespace {ns} {{\n#include "{kernel_name}.inc"\n}}\n'
        + render_dev_buf_cpp(cfg)
        + f"""
using namespace {ns};

void run_trial(int64_t length, int64_t stride) {{
  check({api}SetDevice(0), "{api}SetDevice");
  {cfg.stream_type} stream = nullptr;
  check({api}StreamCreate(&stream), "{api}StreamCreate");

  const size_t total = static_cast<size_t>(length * stride);
  const size_t capacity = total + {guard};
  std::vector<uint16_t> host_in(capacity, 0x3f80);
  std::vector<uint16_t> host_out(capacity, 0xffff);
  if (SPECIALIZED) {{
    host_in[0] = 0x4000;
  }}
  DevBuf<uint16_t> dev_in(capacity), dev_out(capacity);
  dev_in.upload(host_in);
  dev_out.upload(host_out);

  const int64_t rhs_stride = SPECIALIZED ? RHS_STRIDE : stride;
  const View views[] = {{
      {{dev_in.ptr, &length, &stride}},
      {{dev_in.ptr, &length, &rhs_stride}},
      {{dev_out.ptr, &length, &stride}},
  }};
  {kernel_name}(views, static_cast<uint64_t>((length + 255) / 256), stream);
  check({api}StreamSynchronize(stream), "sync");

  const auto out_h = dev_out.download();
  for (size_t i = 0; i < capacity; ++i) {{
    uint16_t expected = 0xffff;
    if (i < total && i % static_cast<size_t>(stride) == 0) {{
      if (SPECIALIZED) {{
        expected = (i == 0) ? 0x4080 : (RHS_STRIDE == 0 ? 0x4040 : 0x4000);
      }} else {{
        expected = 0x4000;
      }}
    }}
    if (out_h[i] != expected) {{
      throw std::runtime_error("value or guard mismatch");
    }}
  }}
  check({api}StreamDestroy(stream), "{api}StreamDestroy");
}}

int main() {{
  const int64_t first = SPECIALIZED ? {spec_n1} : {n1};
  const int64_t second = SPECIALIZED ? {spec_n2} : {n2};
  const int64_t third = SPECIALIZED ? {spec_n1} : {n3};
  auto worker = std::async(std::launch::async, run_trial, first, 2);
  run_trial(second, 1);
  worker.get();
  run_trial(third, 2);
  return 0;
}}
"""
    )


def render_contracts_cpp(cfg, kernel_name, *, check_constexpr_stride=True):
    """Render a C++ test checking alignment, stride, divisibility, and constexpr guards."""
    ns = cfg.namespace
    final_check = (
        "  unit_stride = 2;\n  return rejected() ? 0 : 4;\n"
        if check_constexpr_stride
        else "  return 0;\n"
    )

    return f"""
#include "{cfg.header}"

namespace {ns} {{
#include "{kernel_name}.inc"
}}

int main() {{
  using namespace {ns};
  alignas(16) unsigned char storage[32]{{}};
  int64_t length = 16;
  int64_t unit_stride = 1;
  int64_t zero_stride = 0;
  View views[] = {{
      {{storage, &length, &unit_stride}},
      {{storage + 2, &length, &zero_stride}},
      {{storage, &length, &unit_stride}},
  }};

  auto rejected = [&]() {{
    try {{
      {kernel_name}(views, 0, nullptr);
    }} catch (const std::invalid_argument&) {{
      return true;
    }}
    return false;
  }};

  {kernel_name}(views, 0, nullptr);

  views[0].data = storage + 2;
  if (!rejected()) return 1;
  views[0].data = storage;

  zero_stride = 1;
  if (!rejected()) return 2;
  zero_stride = 0;

  length = 17;
  if (!rejected()) return 3;
  length = 16;

{final_check}}}
"""


def render_null_context_cpp(cfg, kernel_name):
    """Render a C++ test launching from a fresh OS thread with no bound context."""
    api = cfg.api
    ns = cfg.namespace

    return (
        f'#include "{cfg.header}"\n'
        "#include <future>\n#include <vector>\n"
        f'namespace {ns} {{\n#include "{kernel_name}.inc"\n}}\n'
        + render_dev_buf_cpp(cfg)
        + f"""
int main() {{
  using namespace {ns};
  check({api}SetDevice(0), "{api}SetDevice");
  const int64_t length = 256;
  const int64_t stride = 1;
  DevBuf<uint16_t> dev_in(length), dev_out(length);
  dev_in.upload(std::vector<uint16_t>(length, 0x3f80));
  dev_out.clear();

  std::async(std::launch::async, [&] {{
    const View views[] = {{
        {{dev_in.ptr, &length, &stride}},
        {{dev_in.ptr, &length, &stride}},
        {{dev_out.ptr, &length, &stride}},
    }};
    {kernel_name}(views, 1, nullptr);
    check({api}DeviceSynchronize(), "sync");
  }}).get();

  for (uint16_t val : dev_out.download()) {{
    if (val != 0x4000) return 1;
  }}
  return 0;
}}
"""
    )


def render_gemm_cpp(cfg, kernel_name, *, m, n, k):
    """Render a C++ test verifying an all-ones BF16xBF16->FP32 GEMM tile."""
    api = cfg.api
    ns = cfg.namespace

    return (
        f'#include "{cfg.header}"\n'
        "#include <cmath>\n#include <vector>\n"
        f'namespace {ns} {{\n#include "{kernel_name}.inc"\n}}\n'
        + render_dev_buf_cpp(cfg)
        + f"""
int main() {{
  using namespace {ns};
  check({api}SetDevice(0), "{api}SetDevice");
  const int64_t a_sizes[2] = {{{m}, {k}}};
  const int64_t a_strides[2] = {{{k}, 1}};
  const int64_t b_sizes[2] = {{{k}, {n}}};
  const int64_t b_strides[2] = {{{n}, 1}};
  const int64_t c_sizes[2] = {{{m}, {n}}};
  const int64_t c_strides[2] = {{{n}, 1}};
  DevBuf<uint16_t> dev_a({m * k}), dev_b({k * n});
  DevBuf<float> dev_c({m * n});
  dev_a.upload(std::vector<uint16_t>({m * k}, 0x3f80));
  dev_b.upload(std::vector<uint16_t>({k * n}, 0x3f80));
  dev_c.clear();

  const View views[] = {{
      {{dev_a.ptr, a_sizes, a_strides}},
      {{dev_b.ptr, b_sizes, b_strides}},
      {{dev_c.ptr, c_sizes, c_strides}},
  }};
  {kernel_name}(views, 1, nullptr);
  check({api}DeviceSynchronize(), "sync");
  for (float value : dev_c.download()) {{
    if (std::fabs(value - {k}.0f) > 1e-3f) return 1;
  }}
  return 0;
}}
"""
    )
