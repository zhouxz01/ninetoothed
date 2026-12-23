"""CPU-only equivalence checks for the five native Triton AOT exporters."""

import importlib
import inspect
import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

_PLATFORMS = ("nvidia", "hygon", "iluvatar", "metax", "moore")
_WARP_SIZES = dict(zip(_PLATFORMS, (32, 64, 64, 64, 128)))
_SECTIONS = dict(zip(_PLATFORMS, ("cubin", "hsaco", "cubin", "mcfatbin", "mubin")))
_RUNTIME_TYPES = {
    "rhs": "*bf16",
    "rows": "i64",
    "alpha": "fp32",
    "lhs": "*bf16",
    "lhs_stride": "i64",
    "rhs_stride": "i64",
    "cols": "i64",
}
_ARG_NAMES = [*_RUNTIME_TYPES, "BLOCK"]
_SOURCE = (
    "from types import SimpleNamespace\n"
    f"trial_kernel = SimpleNamespace(arg_names={_ARG_NAMES!r})\n"
)
_HINTS = {
    "block": 128,
    "num_warps": 2,
    "num_stages": 1,
    "aligned_inputs": (0, 1),
    "divisible_by": {(0, "sizes", 0): 16, (0, "strides", 0): 16, (1, "sizes", 0): 16},
    "const_strides": {(1, 0): 0},
    "constexpr_params": {(1, "sizes", 0): 64},
}


class _AttrsDescriptor:
    def __init__(self, **kwargs):
        self.constructor_args = kwargs
        self.property_values = {}
        self.arg_properties = {}
        self.slots_initialized = False

    def _init_slots(self):
        self.slots_initialized = True


def _input(name, dtype, shape=(), strides=()):
    return {
        "name": name,
        "type": {
            "attrs": {
                "source_dtype": dtype,
                "source_ndim": len(shape),
                "source_shape": shape,
                "source_strides": strides,
            }
        },
    }


@pytest.fixture(params=_PLATFORMS)
def platform(request):
    return request.param


@pytest.fixture
def exporter(platform):
    module = importlib.import_module(
        f"ninetoothed.backends.materializers.{platform}_aot"
    )

    return getattr(module, f"export_{platform}")


@pytest.fixture
def artifact():
    return SimpleNamespace(
        kernel_name="trial",
        primary_source=_SOURCE,
        sources={"trial.py": _SOURCE, "other.py": "different source"},
        metadata={
            "kernel_name": "trial",
            "ssa": {
                "inputs": [
                    _input("lhs", "bf16", ("rows",), ("lhs_stride",)),
                    _input("rhs", "bf16", ("cols",), ("rhs_stride",)),
                    _input("alpha", "fp32"),
                ]
            },
        },
    )


@pytest.fixture
def triton_mock():
    compile_kernel = Mock()
    ast_source = Mock()
    modules = {
        "triton": SimpleNamespace(compile=compile_kernel),
        "triton.compiler": SimpleNamespace(ASTSource=ast_source),
        "triton.compiler.compiler": SimpleNamespace(AttrsDescriptor=_AttrsDescriptor),
        "triton.backends.compiler": SimpleNamespace(AttrsDescriptor=_AttrsDescriptor),
    }

    with patch.dict(sys.modules, modules):
        yield compile_kernel, ast_source


def _compiled(platform, runtime_types, *, matrix_instruction="v_mmac_f32"):
    backend, arch, convention = {
        "nvidia": ("cuda", 89, "ptx_kernel"),
        "hygon": ("hip", "gfx928", "amdgpu_kernel"),
        "iluvatar": ("cuda", "ivcore11", "iluvatar_kernel"),
        "metax": ("maca", "xcore1000", "metaxgpu_kernel"),
        "moore": ("musa", "mp_22", "mtgpu_kernel"),
    }[platform]
    arg_types = list(runtime_types)

    if platform in ("nvidia", "metax"):
        arg_types.extend(("*i8", "*i8"))

    llir_params = ", ".join(
        f"ptr addrspace(1) %{index}" if kind.startswith("*") else f"{kind} %{index}"
        for index, kind in enumerate(arg_types)
    )
    asm = {"llir": f"define {convention} void @entry({llir_params}) #0 {{\n}}"}

    if platform == "nvidia":
        ptx_params = ",\n".join(
            f".param .u64 .ptr .global param_{index}"
            if kind.startswith("*")
            else f".param .b32 param_{index}"
            for index, kind in enumerate(arg_types)
        )
        asm["ptx"] = f".visible .entry entry(\n{ptx_params}\n) {{}}"

    if platform == "hygon":
        asm["amdgcn"] = f"entry:\n  {matrix_instruction}\n"

    image = {
        "hygon": b"\x7fELF\x02" + bytes(13) + b"\xe0\x00",
        "metax": b"mcfatbin\x00\xff",
    }.get(platform, b"\x7fELF\x02\x00\xff")
    asm[_SECTIONS[platform]] = image
    info = SimpleNamespace(
        name="entry",
        target=SimpleNamespace(
            backend=backend, arch=arch, warp_size=_WARP_SIZES[platform]
        ),
        shared=24,
        global_scratch_size=0,
        profile_scratch_size=0,
    )

    return SimpleNamespace(metadata=info, asm=asm)


def test_export_signature(platform, exporter):
    directory = "output_dir" if platform == "metax" else "directory"
    stages = None if platform == "metax" else 2
    wmma = ", en_wmma=False" if platform == "moore" else ""
    assert str(inspect.signature(exporter)) == (
        f"(artifact, {directory}, *, block=256, num_warps=4, num_stages={stages}, "
        "const_strides=None, aligned_inputs=(), divisible_by=None, constexpr_params=None"
        f"{wmma})"
    )


def _argument_block(platform, specialized):
    expressions = [
        "&views[1].data",
        "&views[0].sizes[0]",
        "views[2].data",
        "&views[0].data",
        "&views[0].strides[0]",
    ]

    if not specialized:
        expressions.extend(("&views[1].strides[0]", "&views[1].sizes[0]"))

    args = [
        f"const_cast<void*>(static_cast<const void*>({value}))" for value in expressions
    ]
    args.extend(["&scratch", "&scratch"] if platform in ("metax", "nvidia") else [])

    if platform == "iluvatar":
        return "  void* args[] = {" + ", ".join(args) + "};\n"
    return "  void* args[] = {\n      " + ",\n      ".join(args) + ",\n  };\n"


def _contract_block(platform, specialized):
    if not specialized:
        return "\n" if platform == "iluvatar" else ""

    alignment = "divisibility mismatch"
    field_alignment = alignment
    stride_alignment = alignment
    layout = "layout mismatch"

    if platform == "metax":
        alignment = "sizes alignment mismatch at input 0, axis 0"
        field_alignment = "sizes alignment mismatch at input 1, axis 0"
        stride_alignment = "strides alignment mismatch at input 0, axis 0"
        layout = "sizes mismatch at input 1, axis 0"

    checks = [
        ("reinterpret_cast<uintptr_t>(views[0].data) % 16 != 0", "unaligned input 0"),
        ("views[0].sizes[0] % 16 != 0", alignment),
        ("views[0].strides[0] % 16 != 0", stride_alignment),
        ("reinterpret_cast<uintptr_t>(views[1].data) % 16 != 0", "unaligned input 1"),
        ("views[1].sizes[0] != 64", layout),
        ("views[1].sizes[0] % 16 != 0", field_alignment),
        ("views[1].strides[0] != 0", "stride mismatch at input 1, axis 0"),
    ]

    if platform == "metax":
        checks[4:6] = reversed(checks[4:6])
    return "".join(
        f'  if ({condition}) {{\n    throw std::invalid_argument("{message}");\n  }}\n'
        for condition, message in checks
    )


def _assert_attrs(platform, attrs, specialized):
    if platform == "hygon":
        assert attrs.constructor_args == {
            "divisible_by_16": {0, 1, 3, 4} if specialized else set(),
            "equal_to_1": set(),
        }
    elif platform in ("iluvatar", "moore"):
        indices = [3, 1, 4, 0, 6] if platform == "iluvatar" else [0, 1, 3, 4, 6]
        assert attrs.property_values == {"tt.divisibility": 16}
        assert attrs.arg_properties == {
            "tt.divisibility": indices if specialized else []
        }
        assert attrs.slots_initialized
    else:
        indices = [3, 4, 0, 1] if platform == "nvidia" else [0, 1, 3, 4]
        assert list(attrs.items()) == [
            ((index,), [["tt.divisibility", 16]])
            for index in (indices if specialized else [])
        ]


@pytest.mark.parametrize("specialized", [False, True], ids=("defaults", "contracts"))
def test_export(
    platform, exporter, artifact, triton_mock, tmp_path, monkeypatch, specialized
):
    compile_kernel, ast_source = triton_mock
    constants = (
        {"rhs_stride": 0, "cols": 64, "BLOCK": 128} if specialized else {"BLOCK": 256}
    )
    runtime = {
        arg: kind for arg, kind in _RUNTIME_TYPES.items() if arg not in constants
    }
    wmma = platform == "moore" and specialized
    compiled = _compiled(platform, runtime.values(), matrix_instruction="v_mfma_f32")
    monkeypatch.setenv("CC", "host-compiler")

    def compile_result(*args, **kwargs):
        assert os.environ.get("CC") == (
            None if platform == "moore" else "host-compiler"
        )

        return compiled

    compile_kernel.side_effect = compile_result
    hints = dict(_HINTS) if specialized else {}

    if wmma:
        hints["en_wmma"] = True

    info = exporter(artifact, tmp_path, **hints)
    assert os.environ["CC"] == "host-compiler"

    kernel, signature = ast_source.call_args.args
    assert kernel.arg_names == _ARG_NAMES
    has_constexprs = platform in ("nvidia", "metax")
    compile_signature = runtime

    if has_constexprs or platform == "hygon":
        compile_signature = {
            arg: "constexpr" if arg in constants else runtime[arg] for arg in _ARG_NAMES
        }

    assert list(signature.items()) == list(compile_signature.items())
    const_keyword = "constexprs" if has_constexprs else "constants"
    assert set(ast_source.call_args.kwargs) == {const_keyword, "attrs"}
    assert ast_source.call_args.kwargs[const_keyword] == constants
    _assert_attrs(platform, ast_source.call_args.kwargs["attrs"], specialized)

    warps = 2 if specialized else 4
    options = {"num_warps": warps}

    if specialized or platform != "metax":
        options["num_stages"] = 1 if specialized else 2

    if platform == "moore":
        options["en_wmma"] = wmma

    compile_kernel.assert_called_once_with(ast_source.return_value, options=options)

    image = compiled.asm[_SECTIONS[platform]]
    warp_size = _WARP_SIZES[platform]
    expected_info = {
        "entry": "entry",
        "bytes": len(image),
        "signature": compile_signature if platform == "metax" else runtime,
    }

    if platform != "metax":
        expected_info["constants"] = constants

    expected_info.update(warps=warps, warp_size=warp_size, shared=24)

    if platform == "moore":
        expected_info["en_wmma"] = wmma

    if platform == "hygon":
        expected_info["has_mmac"] = True

    assert list(info.items()) == list(expected_info.items())

    bytes_csv = ",".join(map(str, image))
    scratch = {
        "nvidia": "  CUdeviceptr scratch = 0;\n",
        "metax": "  void* scratch = nullptr;\n",
    }.get(platform, "")
    assert (tmp_path / "trial.py").read_text() == _SOURCE
    assert (tmp_path / "trial.inc").read_text() == (
        "\nvoid trial(const View* views, uint64_t grid, void* stream) {\n"
        f"  alignas(16) static const unsigned char image[] = {{{bytes_csv}}};\n"
        f"{_contract_block(platform, specialized)}"
        "  static ModuleCache cache;\n"
        f"{scratch}{_argument_block(platform, specialized)}"
        f'  cache.launch(image, "entry", grid, {warps * warp_size}, 24, stream, args);\n'
        "}\n"
    )


@pytest.mark.parametrize(
    "hints, message",
    [
        ({"aligned_inputs": (2,)}, "unknown input"),
        ({"divisible_by": {(0, "sizes", 4): 16}}, "unknown input"),
        ({"divisible_by": {(0, "sizes", 0): 8}}, "16"),
        ({"const_strides": {(0, 0): True}}, "constant stride"),
        ({"constexpr_params": {(0, "sizes", 0): -1}}, "non.?negative"),
    ],
)
def test_invalid_hints(exporter, artifact, triton_mock, tmp_path, hints, message):
    with pytest.raises(ValueError, match=message):
        exporter(artifact, tmp_path, **hints)

    triton_mock[0].assert_not_called()
    assert not (tmp_path / "trial.inc").exists()


def test_invalid_name(platform, exporter, artifact, triton_mock, tmp_path):
    artifact.kernel_name = "invalid-name"

    if platform == "metax":
        # MACA uses the metadata name and the first source in the artifact.
        triton_mock[0].return_value = _compiled(platform, _RUNTIME_TYPES.values())
        exporter(artifact, tmp_path)
        assert (tmp_path / "trial.inc").is_file()
    else:
        with pytest.raises(ValueError, match="C identifier"):
            exporter(artifact, tmp_path)

        triton_mock[0].assert_not_called()


@pytest.mark.parametrize("rejection", ("target", "abi", "image"))
def test_reject_compiled_kernel(
    platform, exporter, artifact, triton_mock, tmp_path, rejection
):
    compiled = _compiled(platform, _RUNTIME_TYPES.values())

    if rejection == "target":
        compiled.metadata.target.backend = "other"
    elif rejection == "abi":
        compiled.asm["llir"] = compiled.asm["llir"].replace(
            "ptr addrspace(1) %0, ", "", 1
        )
    elif platform == "metax":
        compiled.asm["mcfatbin"] = b""
    elif platform == "hygon":
        compiled.asm["hsaco"] = b"\x7fELF\x02" + bytes(15)
    else:
        compiled.asm[_SECTIONS[platform]] = b"\x7fELF\x01"

    triton_mock[0].return_value = compiled

    with pytest.raises(ValueError):
        exporter(artifact, tmp_path)

    assert not (tmp_path / "trial.inc").exists()


def test_corex_missing_entry_preserves_stop_iteration(artifact, triton_mock, tmp_path):
    from ninetoothed.backends.materializers.iluvatar_aot import export_iluvatar

    compiled = _compiled("iluvatar", _RUNTIME_TYPES.values())
    compiled.asm["llir"] = compiled.asm["llir"].replace("@entry", "@other")
    triton_mock[0].return_value = compiled

    with pytest.raises(StopIteration):
        export_iluvatar(artifact, tmp_path)


def test_nvidia_rejects_ptx_without_two_scratch_pointers(
    artifact, triton_mock, tmp_path
):
    from ninetoothed.backends.materializers.nvidia_aot import export_nvidia

    compiled = _compiled("nvidia", _RUNTIME_TYPES.values())
    compiled.asm["ptx"] = compiled.asm["ptx"].replace(".ptr .global param_8", "param_8")
    triton_mock[0].return_value = compiled

    with pytest.raises(ValueError, match="PTX parameter ABI"):
        export_nvidia(artifact, tmp_path)


@pytest.mark.parametrize(
    "instruction, has_mmac", [("v_mmac_f32", True), ("v_add_f32", False)]
)
def test_hygon_matrix_instruction_metadata(
    artifact, triton_mock, tmp_path, instruction, has_mmac
):
    from ninetoothed.backends.materializers.hygon_aot import export_hygon

    triton_mock[0].return_value = _compiled(
        "hygon", _RUNTIME_TYPES.values(), matrix_instruction=instruction
    )
    assert export_hygon(artifact, tmp_path)["has_mmac"] is has_mmac


def test_moore_restores_cc_on_compile_failure(
    artifact, triton_mock, tmp_path, monkeypatch
):
    from ninetoothed.backends.materializers.moore_aot import export_moore

    monkeypatch.setenv("CC", "host-compiler")
    triton_mock[0].side_effect = RuntimeError("compile failed")

    with pytest.raises(RuntimeError, match="compile failed"):
        export_moore(artifact, tmp_path)

    assert os.environ["CC"] == "host-compiler"
