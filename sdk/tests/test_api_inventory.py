# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Compare the documented SDK contract with the actual selectable interfaces."""
from dataclasses import fields
from importlib import import_module
from itertools import product
from pathlib import Path
import json
import re

import hmc_sdk
from hmc_sdk.build.context import CommunicationTarget, NativeBuildContext


_SDK = Path(__file__).resolve().parents[1]
_DOCUMENT = (_SDK / "docs/API.md").read_text(encoding="utf-8")
_API = json.loads((_SDK / "docs/api.json").read_text(encoding="utf-8"))
_CAPABILITIES = ("module", "parameter_precision", "typed_tiling", "shmem")


def _names(cell):
    return set(re.findall(r"`([\w.]+)`", cell))


def test_component_api_inventory(monkeypatch):
    """Each capability combination must have exactly the documented static imports."""
    monkeypatch.syspath_prepend(str(_SDK / "_build"))
    boundary = import_module("_hyper_multicore_bootstrap").load_module("boundary")
    entries = _API["runtime"]
    assert set(entries) == {"base", *_CAPABILITIES}
    for flags in product((False, True), repeat=len(_CAPABILITIES)):
        enabled = {name for name, flag in zip(_CAPABILITIES, flags) if flag}
        selected = {"symbols": ["example_op"], "capabilities": enabled - {"shmem"}}
        expected = {"torch.ops": {"example_op"}}
        for condition in {"base", *enabled}:
            for module, names in entries[condition].items():
                key = module.removeprefix("hyper_multicore").lstrip(".")
                expected.setdefault(key, set()).update(names)
        assert boundary.runtime_surface(selected, "shmem" in enabled) == expected, enabled


def test_development_api_inventory():
    """Check offline imports and the complete version-one build context."""
    rows = _API["development"]
    assert set(rows["hmc_sdk"]) == set(hmc_sdk.__all__)
    for module, names in rows.items():
        loaded = import_module(module)
        for name in names:
            assert hasattr(loaded, name), (module, name)
    for context in (CommunicationTarget, NativeBuildContext):
        members = {field.name for field in fields(context)}
        if context is NativeBuildContext:
            members.add("api_version")
        assert set(_API["build"][context.__name__]) == members


def test_native_api_inventory():
    """A header addition or retirement requires a deliberate contract change."""
    root = _SDK / "include"
    actual = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}
    assert set(_API["headers"]) == actual
    assert set(re.findall(r"`<(hmc_sdk/[^>]+)>`", _DOCUMENT)) == actual


def test_documented_python_inventory():
    """Ignore table widths and extra description columns, keep all symbols under the right condition."""
    expected = {("基础" if condition == "base" else condition, module): set(names)
                for condition, modules in _API["runtime"].items() for module, names in modules.items()}
    expected.update({("", module): set(names)
                     for stage in ("build", "development") for module, names in _API[stage].items()})
    found = {}
    for line in _DOCUMENT.splitlines():
        if not line.lstrip().startswith("|"):
            continue
        cells = [part.strip() for part in line.strip().strip("|").split("|")]
        if not _names(cells[-1]):
            continue
        for index, cell in enumerate(cells[:-1]):
            module = cell.strip("`")
            if module.startswith("hyper_multicore") and index:
                key = cells[0], module
            elif module.startswith("hmc_sdk") or module in _API["build"]:
                key = "", module
            else:
                continue
            found.setdefault(key, set()).update(_names(cells[-1]))
            break
    assert found == expected
