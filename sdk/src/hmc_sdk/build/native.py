# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Build trusted, standalone CANN/Torch projects from the installed SDK."""

from pathlib import Path
import os
import runpy
import shutil
import subprocess
import sys

from hmc_sdk.contract.component import read_manifest


def _roots():
    """Locate either a wheel installation or an unpacked SDK source tree."""
    core = Path(__file__).resolve().parents[1]
    assets = core.parent / "hmc_sdk_native"
    if not assets.is_dir():
        assets = core.parents[1]
        if not (assets / "_build/build_native.py").is_file() or core != assets / "src/hmc_sdk":
            raise FileNotFoundError("Native toolchain missing from SDK installation")
    return core, assets


def initialize(destination: Path, *, shmem: bool = False):
    """Copy a complete editable project without downloading or importing a framework."""
    _, assets = _roots()
    shutil.copytree(assets / "templates/vector_double", destination, ignore=_ignore)
    if shmem:
        file = destination / "component.toml"
        text = file.read_text(encoding="utf-8")
        file.write_text(text.replace("requires = []", 'requires = ["shmem"]'), encoding="utf-8")


def _components(projects):
    components = {}
    for path in projects:
        project = path.resolve(strict=True)
        manifest = read_manifest(project / "component.toml")
        name = manifest["name"]
        if not name.isidentifier() or not name.isascii() or name in components:
            raise ValueError(f"Invalid or duplicate component name: {name}")
        if not (project / "product.toml").is_file():
            raise ValueError(f"Missing product.toml in {project}")
        components[name] = project
    if not components:
        raise ValueError("At least one component is required")
    return components


def _ignore(folder, entries):
    ignored = {".git", "__pycache__", ".pytest_cache", "dist", ".venv"}
    for name in set(entries) - ignored:
        path = Path(folder) / name
        if path.is_symlink():
            raise ValueError(f"Symlink in SDK input: {path}")
    return ignored | ({"templates"} if Path(folder).name == "hmc_sdk_native" else set())


def stage(projects, workdir):
    """Make one private, self-contained build tree. Never overwrite the caller's files."""
    core, assets = _roots()
    projects = _components(projects)
    root = workdir.resolve()
    if any(root.is_relative_to(source) for source in (*projects.values(), core, assets)):
        raise ValueError("Work directory must be outside the SDK and input components")
    root.mkdir(parents=True, exist_ok=False)
    sdk = root / "sdk"
    if assets == core.parents[1]:
        # Source and wheel use exactly the same asset inventory.
        runpy.run_path(str(assets / "_assets.py"))["copy_assets"](assets, sdk)
    else:
        shutil.copytree(assets, sdk, ignore=_ignore)
    shutil.copytree(core, sdk / "src/hmc_sdk", ignore=_ignore)
    for name, path in projects.items():
        shutil.copytree(path, root / "operators" / name, ignore=_ignore)
    for name in ("LICENSE", "Third_Party_Open_Source_Software_Notice", "README.md"):
        shutil.copyfile(sdk / name, root / name)
    shutil.copyfile(sdk / "tools/requirements.txt", root / "requirements.txt")
    for name in ("setup.py", "build.sh", "MANIFEST.in"):
        shutil.copyfile(sdk / "tools" / name, root / name)
    return sorted(projects)


def build_native(args):
    """Use the repository's planner, dependency locks, compilers and wheel checks."""
    root = args.workdir.resolve()
    names = stage(args.component, root)
    if args.deps:
        deps = args.deps.resolve(strict=True)
        if root.is_relative_to(deps) or deps.is_relative_to(root):
            raise ValueError("Dependency cache and work directory must be separate")
        shutil.copytree(deps, root / "build/native/deps", symlinks=True)
    command = [sys.executable, str(root / "sdk/_build/build_native.py"), "--component", ",".join(names),
               "--soc-list", args.soc_list, "--tests", "off"]
    if args.jobs is not None:
        command.extend(["--jobs", str(args.jobs)])
    if args.all:
        command.append("--all")
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("PYTHONPATH", None)
    subprocess.run(command, cwd=root, env=env, check=True)
