"""Pure C++ MACA AOT contract and concurrency tests for MetaX C500."""

import importlib.util
import os

import pytest

import ninetoothed as nt
from tests._triton_aot_test_utils import (
    PlatformCppConfig,
    assert_dynamic_add_metadata,
    compile_and_run_cpp,
    lower_bf16_add,
    materializer_include_dir,
    render_contracts_cpp,
    render_dynamic_add_cpp,
)

_CFG = PlatformCppConfig("ninetoothed::metax", "metax_aot.hpp", "mc", "mcStream_t")


def _require_maca():
    maca = os.environ.get("MACA_PATH")

    if not maca:
        pytest.skip("MACA toolchain required")

    import triton

    if triton.runtime.driver.active.get_current_target().backend != "maca":
        pytest.skip("MACA device required")

    return maca


def _run_cpp(tmp_path, name, source_text, maca, *, extra_flags=(), check_ldd=False):
    source = tmp_path / f"{name}.cpp"
    source.write_text(source_text, encoding="utf-8")
    compile_and_run_cpp(
        source,
        tmp_path / name,
        include_dirs=(
            materializer_include_dir(),
            tmp_path,
            f"{maca}/include",
            f"{maca}/include/mcr",
        ),
        lib_dirs=(f"{maca}/lib",),
        libs=("mcruntime",),
        extra_flags=extra_flags,
        check_no_python=check_ldd,
        timeout=30,
    )


@pytest.mark.parametrize("y_stride", [None, 0, 1])
def test_metax_dynamic_and_specialized_aot(tmp_path, y_stride):
    maca = _require_maca()
    from ninetoothed.backends.materializers import metax_aot

    specialized = y_stride is not None
    info = metax_aot.export_metax(
        lower_bf16_add("dynamic_add"),
        tmp_path,
        const_strides={(1, 0): y_stride} if specialized else None,
        aligned_inputs=(0,) if specialized else (),
        divisible_by={(0, "sizes", 0): 16} if specialized else None,
    )
    assert_dynamic_add_metadata(
        info,
        specialized=specialized,
        report_compile_signature=True,
        warp_size=64,
    )
    _run_cpp(
        tmp_path,
        "test_bin",
        render_dynamic_add_cpp(
            _CFG,
            "dynamic_add",
            n3=1027,
            specialized_n1=1040,
            specialized_n2=256,
        ),
        maca,
        extra_flags=(
            f"-DSPECIALIZED={int(specialized)}",
            f"-DRHS_STRIDE={y_stride or 0}",
        ),
        check_ldd=True,
    )


def test_metax_contract_rejection(tmp_path):
    maca = _require_maca()
    from ninetoothed.backends.materializers import metax_aot

    metax_aot.export_metax(
        lower_bf16_add("checked_add"),
        tmp_path,
        const_strides={(1, 0): 0},
        aligned_inputs=(0,),
        divisible_by={(2, "sizes", 0): 16},
        constexpr_params={(0, "strides", 0): 1},
    )
    _run_cpp(tmp_path, "contracts", render_contracts_cpp(_CFG, "checked_add"), maca)


def test_metax_invalid_hints_rejected(tmp_path):
    _require_maca()
    from ninetoothed.backends.materializers import metax_aot

    artifact = lower_bf16_add("bad_hints")

    with pytest.raises(ValueError):
        metax_aot.export_metax(artifact, tmp_path, const_strides={(0, 0): 2})

    with pytest.raises(ValueError):
        metax_aot.export_metax(artifact, tmp_path, divisible_by={(0, "sizes", 0): 8})

    with pytest.raises(ValueError):
        metax_aot.export_metax(artifact, tmp_path, aligned_inputs=(9,))


def test_ptr_store_cumsum_dot_ieee_and_scalar_div16(tmp_path):
    """Verify ptr_store_program, masked load/store, cumsum, dot_ieee, and scalar div16."""
    _require_maca()
    from ninetoothed.backends.materializers import metax_aot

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

    metax_aot.export_metax(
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
