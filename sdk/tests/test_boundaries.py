# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Check source boundaries in an exported SDK with no surrounding checkout."""

import ast
from importlib.util import resolve_name
from pathlib import Path
import re
import sys

ROOT = Path(__file__).parents[1] / "src/hmc_sdk"


def _imports(source):
    package = ".".join(source.relative_to(ROOT.parent).parts[:-1])
    for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from (item.name for item in node.names)
        elif isinstance(node, ast.ImportFrom):
            yield resolve_name("." * node.level + (node.module or ""), package)


def test_sdk_dependencies_are_one_way():
    """Core and contracts stand alone. Only the build layer assembles both."""
    layers = {
        "core": {"core"},
        "contract": {"contract"},
        "providers": {"providers", "core", "contract"},
        "build": {"build", "contract", "core"},
        "__init__.py": {"build", "contract"},
    }
    for path in ROOT.rglob("*.py"):
        owner = path.relative_to(ROOT).parts[0]
        for name in _imports(path):
            top, _, module = name.partition(".")
            if top == "hmc_sdk":
                assert module.split(".")[0] in layers[owner], (path, name)
            elif top not in sys.stdlib_module_names:
                assert (owner, top) in {("contract", "tomllib"), ("contract", "tomli"), ("build", "wheel")}, (path, name)


def test_device_headers_are_self_contained():
    """Device headers may include adjacent SDK headers and the compiler API."""
    for path in (ROOT / "include").rglob("*.h*"):
        system = re.findall(r'^\s*#include\s*<([^>]+)>', path.read_text(encoding="utf-8"), re.MULTILINE)
        for name in system:
            if name == "shmem.h":
                assert path.relative_to(ROOT / "include/hmc_sdk").parts[0] == "comm"
            else:
                assert name in {"cstddef", "cstdint", "cstring"}, (path, name)
        for name in re.findall(r'^\s*#include\s*"([^"]+)"', path.read_text(encoding="utf-8"), re.MULTILINE):
            if name == "kernel_operator.h":
                continue
            header = (path.parent / name).resolve()
            assert header.is_relative_to(ROOT / "include") and header.is_file(), (path, name)


def test_native_assets_do_not_reference_an_operator_checkout():
    """The native toolchain can consume selected projects, never a fixed business checkout."""
    sdk = ROOT.parents[1]
    for name in ("_build", "adapters", "tools", "cmake", "tasks", "shmem"):
        for path in (sdk / name).rglob("*"):
            if path.suffix not in {".py", ".sh", ".bash", ".json", ".cmake", ".txt"}:
                continue
            source = path.read_text(encoding="utf-8")
            assert not re.search(r"(?:products/|operators/mega_|hyper_multicore.modules.mega_)", source), path
