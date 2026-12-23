"""Shared export pipeline for native Triton AOT launchers."""

import re
from abc import ABC, abstractmethod
from contextlib import nullcontext
from pathlib import Path

from ninetoothed.compiler.runtime import import_python_module


def _split_top_level_params(param_list):
    """Split an LLIR signature without splitting nested parenthesized types."""
    param_list = param_list.strip()

    if not param_list:
        return []

    params = []
    start = depth = 0

    for index, char in enumerate(param_list):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "," and depth == 0:
            params.append(param_list[start:index].strip())
            start = index + 1

    params.append(param_list[start:].strip())

    return params


def llir_entry_params(llir, name, platform, calling_convention=None):
    """Return the LLIR entry and its top-level parameters."""
    marker = f"@{name}("

    if calling_convention is None:
        lines = (line for line in llir.splitlines() if line.startswith("define "))
    else:
        marker = f"define {calling_convention} void {marker}"
        lines = llir.splitlines()

    entry = next((line for line in lines if marker in line), None)

    if entry is None:
        raise ValueError(f"The {platform} kernel entry @{name} not found in LLIR.")

    tail = entry.split(marker, 1)[1]
    depth = 1

    for index, char in enumerate(tail):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1

            if depth == 0:
                return entry, _split_top_level_params(tail[:index])

    raise ValueError(f"Malformed {platform} LLIR signature: {entry}.")


def property_attrs(descriptor, indices):
    """Populate the divisibility property on older Triton fork descriptors."""
    attrs = descriptor()
    attrs.property_values["tt.divisibility"] = 16
    attrs.arg_properties["tt.divisibility"] = indices
    attrs._init_slots()

    return attrs


def elf64_image(compiled, section, error, *, machine=None):
    """Extract an ELF64 image and check its machine ID when required."""
    image = compiled.asm[section]

    if not image.startswith(b"\x7fELF\x02") or (
        machine is not None and int.from_bytes(image[18:20], "little") != machine
    ):
        raise ValueError(error)
    return image


def _guard(condition, message):
    return f'  if ({condition}) {{\n    throw std::invalid_argument("{message}");\n  }}'


class TritonAotExporter(ABC):
    """Compile a lowered Triton artifact and emit a native C++ launch unit."""

    _encoding = None
    _source_encoding = None
    _invalid_name = "kernel name must be a valid C identifier"
    _unknown_layout = "unknown input index or layout axis in AOT hints"
    _invalid_divisor = "divisibility factor must be 16"
    _invalid_constant = "expected a nonnegative integer layout constant"
    _divisibility_mismatch = "divisibility mismatch"
    _layout_mismatch = "layout mismatch"
    _divisibility_first = False
    _aligned_input_must_be_present = True
    _constexpr_signature = False
    _constants_keyword = "constants"
    _report_compile_signature = False
    _compact_args = False
    _scratch_declaration = ""

    def export(
        self,
        artifact,
        directory,
        *,
        block,
        num_warps,
        num_stages,
        const_strides,
        aligned_inputs,
        divisible_by,
        constexpr_params,
    ):
        """Write the generated source and launch unit, then return export metadata."""
        import triton
        from triton.compiler import ASTSource

        descriptor = self._load_attrs_descriptor()
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        name = self._kernel_name(artifact)
        source = out_dir / f"{name}.py"
        source.write_text(
            self._kernel_source(artifact),
            encoding=self._source_encoding or self._encoding,
        )
        kernel = getattr(import_python_module(source), f"{name}_kernel")
        arg_names = kernel.arg_names
        bindings, constants, divisible_symbols, checks = self._build_bindings(
            arg_names,
            artifact.metadata,
            block=block,
            const_strides=const_strides,
            aligned_inputs=aligned_inputs,
            divisible_by=divisible_by,
            constexpr_params=constexpr_params,
        )
        runtime_signature = {
            arg: bindings[arg][0] for arg in arg_names if arg not in constants
        }
        signature = runtime_signature

        if self._constexpr_signature:
            signature = {
                arg: "constexpr" if arg in constants else runtime_signature[arg]
                for arg in arg_names
            }

        attrs = self._attributes(descriptor, arg_names, constants, divisible_symbols)
        options = self._compile_options(num_warps, num_stages)

        with self._compile_context():
            compiled = triton.compile(
                ASTSource(
                    kernel,
                    signature,
                    attrs=attrs,
                    **{self._constants_keyword: constants},
                ),
                options=options,
            )

        image, extra_metadata = self._validate_image(compiled, runtime_signature)
        info = compiled.metadata
        params = [bindings[arg][1] for arg in runtime_signature]
        unit = self._launch_unit(name, image, params, checks, info, num_warps)
        (out_dir / f"{name}.inc").write_text(unit, encoding=self._encoding)

        metadata = {
            "entry": info.name,
            "bytes": len(image),
            "signature": signature
            if self._report_compile_signature
            else runtime_signature,
        }

        if not self._report_compile_signature:
            metadata["constants"] = constants

        metadata.update(
            warps=num_warps, warp_size=info.target.warp_size, shared=info.shared
        )
        metadata.update(extra_metadata)

        return metadata

    def _kernel_name(self, artifact):
        name = artifact.kernel_name

        if not re.fullmatch(r"[A-Za-z_]\w*", name):
            raise ValueError(self._invalid_name)
        return name

    def _kernel_source(self, artifact):
        return artifact.primary_source

    def _load_attrs_descriptor(self):
        return None

    @abstractmethod
    def _attributes(self, descriptor, arg_names, constants, divisible_symbols):
        """Build the divisibility attributes in the platform's Triton format."""

    def _compile_options(self, num_warps, num_stages):
        return {"num_warps": num_warps, "num_stages": num_stages}

    def _compile_context(self):
        return nullcontext()

    @abstractmethod
    def _validate_image(self, compiled, runtime_signature):
        """Check the target and ABI, then return the image and extra metadata."""

    def _build_bindings(
        self,
        arg_names,
        meta,
        *,
        block,
        const_strides,
        aligned_inputs,
        divisible_by,
        constexpr_params,
    ):
        strides = dict(const_strides or {})
        aligned = set(aligned_inputs)
        multiples = dict(divisible_by or {})
        fixed = dict(constexpr_params or {})
        layout_hints = (
            (multiples, fixed) if self._divisibility_first else (fixed, multiples)
        )
        bindings = {}
        constants = {}
        divisible_symbols = []
        checks = []

        for index, value in enumerate(meta["ssa"]["inputs"]):
            attrs = value["type"]["attrs"]
            dtype = attrs["source_dtype"]
            name = value["name"]
            data = f"views[{index}].data"

            if attrs["source_ndim"]:
                if index in aligned:
                    aligned.remove(index)

                    if self._aligned_input_must_be_present:
                        arg_names.index(name)

                    divisible_symbols.append(name)
                    checks.append(
                        _guard(
                            f"reinterpret_cast<uintptr_t>({data}) % 16 != 0",
                            f"unaligned input {index}",
                        )
                    )

                bindings[name] = ("*" + dtype, f"&{data}")
            else:
                if index in multiples:
                    expected = multiples.pop(index)

                    if type(expected) is not int or expected != 16:
                        raise ValueError(self._invalid_divisor)

                    if name in arg_names:
                        divisible_symbols.append(name)

                    checks.append(
                        _guard(
                            f"*static_cast<const int64_t*>({data}) % {expected} != 0",
                            self._divisibility_mismatch,
                        )
                    )

                bindings[name] = (dtype, data)

            for field, symbols in (
                ("sizes", attrs["source_shape"]),
                ("strides", attrs["source_strides"]),
            ):
                for axis, symbol in enumerate(symbols):
                    key = (index, field, axis)
                    member = f"views[{index}].{field}[{axis}]"
                    bindings[symbol] = ("i64", f"&{member}")

                    for hints in layout_hints:
                        if key not in hints:
                            continue

                        expected = hints.pop(key)

                        if hints is multiples:
                            if type(expected) is not int or expected != 16:
                                raise ValueError(self._invalid_divisor)

                            if symbol in arg_names:
                                divisible_symbols.append(symbol)

                            condition = f"{member} % {expected} != 0"
                            message = self._divisibility_mismatch
                        else:
                            if type(expected) is not int or expected < 0:
                                raise ValueError(self._invalid_constant)

                            if symbol in arg_names:
                                constants[symbol] = expected

                            condition = f"{member} != {expected}"
                            message = self._layout_mismatch

                        checks.append(
                            _guard(
                                condition,
                                message.format(field=field, index=index, axis=axis),
                            )
                        )

                    if field == "strides" and (index, axis) in strides:
                        stride = strides.pop((index, axis))

                        if type(stride) is not int or stride not in (0, 1):
                            raise ValueError("The constant stride must be 0 or 1.")

                        if symbol in arg_names:
                            constants[symbol] = stride

                        checks.append(
                            _guard(
                                f"{member} != {stride}",
                                f"stride mismatch at input {index}, axis {axis}",
                            )
                        )

        if strides or aligned or multiples or fixed:
            raise ValueError(self._unknown_layout)

        if "BLOCK" in arg_names:
            constants["BLOCK"] = block
        return bindings, constants, divisible_symbols, checks

    def _launch_unit(self, name, image, params, checks, info, num_warps):
        check_block = "\n".join(checks)

        if checks or self._compact_args:
            check_block += "\n"

        args = [
            f"const_cast<void*>(static_cast<const void*>({param}))" for param in params
        ]

        if self._scratch_declaration:
            args.extend(("&scratch", "&scratch"))

        if self._compact_args:
            args_block = "  void* args[] = {" + ", ".join(args) + "};\n"
        else:
            args_block = (
                "  void* args[] = {\n      " + ",\n      ".join(args) + ",\n  };\n"
            )

        image_bytes = ",".join(map(str, image))
        threads = num_warps * info.target.warp_size

        return (
            f"\nvoid {name}(const View* views, uint64_t grid, void* stream) {{\n"
            f"  alignas(16) static const unsigned char image[] = {{{image_bytes}}};\n"
            f"{check_block}"
            "  static ModuleCache cache;\n"
            f"{self._scratch_declaration}"
            f"{args_block}"
            f'  cache.launch(image, "{info.name}", grid, {threads}, {info.shared}, '
            "stream, args);\n"
            "}\n"
        )
