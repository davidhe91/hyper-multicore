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
"""Check standalone import, path and locked-patch boundaries without importing Torch."""

import ast
import hashlib
import json
from pathlib import Path
import re
import runpy

ROOT = Path(__file__).absolute().parents[1]
PRODUCT_ROOTS = (ROOT / "sdk", ROOT / "sdk/adapters", *sorted((ROOT / "operators").glob("*/python")))


def _check_component_boundary(path, node, failures):
    """Components may use their own private modules but not private runtime imports."""
    if not isinstance(node, (ast.Import, ast.ImportFrom)):
        return
    modules = ([node.module or ""] if isinstance(node, ast.ImportFrom) else [item.name for item in node.names])
    for module in modules:
        parts = module.split(".")
        if parts[0] == "hmc_sdk":
            failures.append(f"Development SDK imported at runtime: {path}:{node.lineno}")
        if parts[0] != "hyper_multicore":
            continue
        private = any(part.startswith("_") for part in parts[1:])
        if isinstance(node, ast.ImportFrom):
            private |= any(alias.name.startswith("_") for alias in node.names)
        if private:
            local = ROOT.joinpath(*path.relative_to(ROOT).parts[:3], *parts[1:])
            if not local.with_suffix(".py").is_file() and not (local / "__init__.py").is_file():
                failures.append(f"Private runtime dependency: {path}:{node.lineno}: {module}")


def _check_imports(path: Path, node: ast.AST, failures: list[str]) -> None:
    """Resolve local modules in both the product and its private SDK package."""
    imports = ([node.module or ""] if isinstance(node, ast.ImportFrom)
               else [alias.name for alias in node.names] if isinstance(node, ast.Import) else [])
    for module in imports:
        if module == "hyper_parallel" or module.startswith("hyper_parallel."):
            failures.append(f"Forbidden downstream import: {path}:{node.lineno}: {module}")
        if module.startswith(("tests.torch.multicore", "tests.ut.core.multicore")):
            failures.append(f"Stale test path: {path}:{node.lineno}: {module}")
        if module.startswith(("hyper_multicore.", "tests.")):
            parts = module.split(".")
            candidates = [ROOT.joinpath(*parts)]
            if parts[0] == "hyper_multicore":
                candidates.extend(root.joinpath(*parts[1:]) for root in PRODUCT_ROOTS)
                if parts[1:3] == ["scheduler", "_core"]:
                    candidates.append(ROOT.joinpath("sdk/src/hmc_sdk/core", *parts[3:]))
                elif parts[1] == "tasks":
                    candidates.append(ROOT.joinpath("sdk/src/hmc_sdk/providers/compute", *parts[2:]))
                elif parts[1:3] == ["shmem", "_comm"]:
                    candidates.append(ROOT.joinpath("sdk/src/hmc_sdk/providers/comm", *parts[3:]))
            if not any(path.is_dir() or path.with_suffix(".py").is_file() for path in candidates):
                failures.append(f"Missing local import: {path}:{node.lineno}: {module}")


def _check_launcher(path: Path, tree: ast.AST, failures: list[str]) -> None:
    """Keep heavy framework imports out of test launchers."""
    if path.relative_to(ROOT).parts[:2] == ("tests", "torch") and path.name.startswith("test_"):
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [node.module or ""] if isinstance(node, ast.ImportFrom) else [x.name for x in node.names]
                if any(name.split(".")[0] in {"torch", "torch_npu", "hyper_multicore"} for name in names):
                    failures.append(f"Heavy import in launcher: {path}:{node.lineno}")


def _check_dynamic_imports(path: Path, tree: ast.AST, failures: list[str]) -> None:
    """Reject dynamic references to downstream modules."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            value = node.args[0].value
            if name in {"import_module", "__import__", "find_spec"} and isinstance(value, str):
                if value == "hyper_parallel" or value.startswith("hyper_parallel."):
                    failures.append(f"Dynamic downstream lookup: {path}:{node.lineno}")


def _check_patches(failures: list[str]) -> int:
    """Verify every locked dependency patch and return the number checked."""
    dependency_helpers = runpy.run_path(str(ROOT / "sdk/_build/prepare_dependencies.py"))
    dependencies = dependency_helpers["load_dependency_locks"]()
    patches = 0
    for dependency in dependencies.values():
        for revision in dependency_helpers["dependency_revisions"](dependency).values():
            for patch in revision.get("patches", []):
                patches += 1
                path = ROOT / patch["path"]
                if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != patch["sha256"]:
                    failures.append(f"Locked patch missing or changed: {path}")
    return patches


def main() -> None:
    """Reject old executable imports/paths and changed dependency patches; print counts."""
    failures = []
    checked = 0
    files = [path for directory in ("hyper_multicore", "sdk", "operators", "tests", "scripts", "examples")
             for path in (ROOT / directory).rglob("*") if path.is_file()]
    files.extend(ROOT / name for name in ("setup.py", "build.sh", "MANIFEST.in", "requirements.txt"))
    for path in files:
        if path.suffix == ".py":
            checked += 1
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            relative = path.relative_to(ROOT).parts
            component = relative[0] == "operators" and relative[2:3] == ("python",)
            for node in ast.walk(tree):
                if component:
                    _check_component_boundary(path, node, failures)
                _check_imports(path, node, failures)
            _check_launcher(path, tree, failures)
            _check_dynamic_imports(path, tree, failures)
        if path.suffix in {".py", ".sh", ".bash", ".cmake", ".json", ".cpp", ".h", ".hpp"} or path.name in {
            "CMakeLists.txt", "MANIFEST.in", "requirements.txt"
        }:
            source = path.read_text(encoding="utf-8")
            old_name = "hyper" + "_parallel"
            pattern = rf"{old_name}[/\\]|{old_name}::|{old_name.upper()}_|torch\.ops\.{old_name}"
            if re.search(pattern, source):
                failures.append(f"Old executable identity/path: {path}")
    patches = _check_patches(failures)
    if failures:
        raise SystemExit("\n".join(failures))
    print(json.dumps({"python_files_parsed": checked, "locked_patches_verified": patches,
                      "downstream_imports": 0, "stale_paths": 0}, indent=2))


if __name__ == "__main__":
    main()
