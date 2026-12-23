"""Pure C++ MACA AOT contract and concurrency tests for MetaX C500."""

import os

import pytest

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
