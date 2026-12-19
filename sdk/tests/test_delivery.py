# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the standalone delivery contract without CANN or hardware."""

import json
from pathlib import Path
import shutil
import zipfile

import pytest

from hmc_sdk.build.delivery import package, verify
from hmc_sdk.build.external import build, prepare


def _component(tmp_path, name):
    root = shutil.copytree(Path(__file__).parents[1] / "examples/scale", tmp_path / name)
    source = root / "component.toml"
    source.write_text(source.read_text().replace("scale", name).replace("Scale", name.title()))
    (root / "scale.asc").rename(root / f"{name}.asc")
    (root / "acme_scale.py").rename(root / f"acme_{name}.py")
    (root / "build.py").write_text(f'''import pathlib, subprocess
subprocess.run(["c++", "-x", "c++", "-shared", "-fPIC", "-", "-o", "lib{name}.so"],
               input=b"extern \\"C\\" int Test() {{ return 101; }}", check=True)
''')
    return root


def test_stale_source_rejected_before_execution(tmp_path):
    """Changing the component or build SDK invalidates the plan."""
    root = _component(tmp_path, "example")
    document = prepare([root], "arch35", "test")
    with pytest.raises(ValueError, match="outside"):
        build([root], document, root / "bad", "test")
    (root / "build.py").write_text("raise RuntimeError('must not run')")
    with pytest.raises(ValueError, match="changed"):
        build([root], document, tmp_path / "work", "test")
    assert not (tmp_path / "work").exists()


def test_combine_and_verify(tmp_path):
    """Two independent components can reuse an opcode without sharing object paths."""
    pytest.importorskip("wheel.wheelfile")
    if not shutil.which("c++"):
        pytest.skip("C++ compiler required for the ELF test")
    roots = [_component(tmp_path, name) for name in ("first", "second")]
    plan = prepare(roots, "arch35", "test")
    assert plan == prepare(roots[::-1], "arch35", "test")
    work = tmp_path / "work"
    build(roots, plan, work, "test")
    path = package(work, tmp_path, "example", "1.0")
    assert verify(path, "arch35") == json.loads((work / "product.json").read_text())
    with pytest.raises(ValueError, match="target"):
        verify(path, "arch22")
    with pytest.raises(FileExistsError):
        package(work, tmp_path, "example", "1.0")
    (work / "payload/acme_first/libfirst.so").write_bytes(b"bad")
    with pytest.raises(ValueError, match="changed"):
        package(work, tmp_path, "example", "1.1")
    with zipfile.ZipFile(path, "a") as archive:
        archive.writestr("leftover.o", b"unrelated")
    with pytest.raises(ValueError, match="contents"):
        verify(path)
