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
import sys
import tempfile

ROOT = Path(__file__).absolute().parents[1]
def _python_paths():
    """Use the selected product inventory, including generated modules and mounted packages."""
    import subprocess
    with tempfile.TemporaryDirectory() as directory:
        subprocess.run([sys.executable, str(ROOT / "scripts/prepare_python.py"), directory],
                       check=True, stdout=sys.stderr)
        root = Path(directory)
        files = {path.relative_to(root).with_suffix("").parts for path in root.rglob("*.py")}
        return files | {module[:i] for module in files for i in range(1, len(module))}


def _check_projects(failures):
    """Apply the same boundary as the standalone compiler, including component-owned patches."""
    sdk = ROOT / "sdk"
    sys.path[:0] = [str(sdk), str(sdk / "src")]
    try:
        planner = runpy.run_path(str(sdk / "plan.py"))
    finally:
        del sys.path[:2]
    patches = 0
    for path in (ROOT / "operators").glob("*/component.toml"):
        name = path.parent.name
        declaration = planner["_declaration"](name)
        recipe = planner["_product"](name)
        try:
            with tempfile.TemporaryDirectory() as work:
                planner["_project"](Path(work), [name], declaration["targets"])
        except ValueError as error:
            failures.append(str(error))
        for mount in recipe.get("mounts", ()):
            if "patch" in mount:
                patches += 1
                patch = path.parent / mount["patch"]
                if not patch.is_file() or hashlib.sha256(patch.read_bytes()).hexdigest() != mount["sha256"]:
                    failures.append(f"Component patch missing or changed: {patch}")
    return patches


def _check_imports(path: Path, node: ast.AST, failures: list[str], modules) -> None:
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
            candidate = ROOT.joinpath(*parts)
            exists = (tuple(parts) in modules if parts[0] == "hyper_multicore"
                      else candidate.is_dir() or candidate.with_suffix(".py").is_file())
            if not exists:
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
    modules = _python_paths()
    files = [path for directory in ("src", "sdk", "operators", "tests", "scripts", "examples")
             for path in (ROOT / directory).rglob("*") if path.is_file()]
    files.extend(ROOT / name for name in ("setup.py", "build.sh", "MANIFEST.in", "requirements.txt"))
    for path in files:
        if path.suffix == ".py":
            checked += 1
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                _check_imports(path, node, failures, modules)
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
    patches = _check_patches(failures) + _check_projects(failures)
    if failures:
        raise SystemExit("\n".join(failures))
    print(json.dumps({"python_files_parsed": checked, "locked_patches_verified": patches,
                      "downstream_imports": 0, "stale_paths": 0}, indent=2))


if __name__ == "__main__":
    main()
