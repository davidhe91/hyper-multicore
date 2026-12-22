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
"""Package standalone Python sources and an explicitly built native payload."""

import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parents[2]
BOOTSTRAP_NAME = "_hyper_multicore_bootstrap"
if BOOTSTRAP_NAME not in sys.modules:
    bootstrap_spec = importlib.util.spec_from_file_location(
        BOOTSTRAP_NAME, ROOT / "sdk/_build/_hyper_multicore_bootstrap.py"
    )
    bootstrap_module = importlib.util.module_from_spec(bootstrap_spec)
    sys.modules[BOOTSTRAP_NAME] = bootstrap_module
    bootstrap_spec.loader.exec_module(bootstrap_module)
load_module = sys.modules[BOOTSTRAP_NAME].load_module

BUILD_HELPERS = load_module("artifacts")
COMPONENT_VERSION = BUILD_HELPERS.COMPONENT_VERSION
payload = os.environ.get("HYPER_MULTICORE_NATIVE_OUTPUT_ROOT", "").strip()
info = (
    json.loads((Path(payload) / "build_info.json").read_text(encoding="utf-8"))
    if payload and "sdist" not in sys.argv
    else None
)


SELECTED = bool(info and info.get("components"))


def get_install_requires() -> list[str]:
    """Read runtime requirements without constraining framework distribution versions."""
    requirements = [
        line.strip()
        for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if SELECTED and not info["providers"]["comm"]:
        return [item for item in requirements if not item.lower().startswith("pyyaml")]
    return requirements


class BuildPy(build_py):
    """Copy only a validated, explicitly selected native payload into a wheel."""

    def run(self) -> None:
        """Reject release wheels without native files; permit editable Host development."""
        if info is None and "editable_wheel" not in sys.argv:
            raise RuntimeError("Native payload required for wheels; run bash build.sh. Use editable for Host UT.")
        if info is not None:
            BUILD_HELPERS.validate_payload(Path(payload), info)
            # Removed modules and native libraries must not survive an incremental wheel build.
            package_build = Path(self.build_lib) / "hyper_multicore"
            if package_build.exists():
                shutil.rmtree(package_build)
        if info is None:
            super().run()
        elif not SELECTED:
            self._full_product(package_build)
        if info is not None:
            shutil.copytree(payload, Path(self.build_lib) / "hyper_multicore", dirs_exist_ok=True)

    @staticmethod
    def _copy_modules(product: Path, root: Path) -> None:
        """Copy declared runtime data and Python sources, rejecting ambiguous owners."""
        sources = [product, product / "adapters", ROOT / "hyper_multicore"]
        sources.extend(ROOT / "operators" / name / "python" for name in BUILD_HELPERS.FULL.components)
        resources = {item for component in BUILD_HELPERS.FULL.declarations
                     for item in component.get("runtime_files", ())}
        for source in sources:
            for item in source.rglob("*"):
                path = item.relative_to(source)
                if source == product and len(path.parts) > 1 and path.parts[0] not in {
                        "tasks", "modules", "diagnostics", "scheduler", "shmem", "ops"}:
                    continue
                if ((item.suffix not in {".py", ".yaml"} and path.as_posix() not in resources) or "_build" in path.parts
                        or path.as_posix() in {"plan.py", "setup.py", "_assets.py", "api.py", "__init__.py"}):
                    continue
                destination = root / path
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    raise ValueError(f"Duplicate installed file: {path}")
                shutil.copyfile(item, destination)

    @staticmethod
    def _full_product(root: Path) -> None:
        """Keep the installed import tree stable without shipping the development SDK."""
        product = ROOT / "sdk"
        sdk = ROOT / "sdk/src/hmc_sdk"
        BuildPy._copy_modules(product, root)
        load_module("products").bind_runtime(root, BUILD_HELPERS.FULL.declarations)
        shutil.copyfile(ROOT / "hyper_multicore/api.py", root / "__init__.py")
        for directory, name in (("core", "scheduler/_core"), ("providers/comm", "shmem/_comm"),
                                ("include/hmc_sdk/runtime", "ops/runtime/core")):
            shutil.copytree(sdk / directory, root / name, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("__pycache__"))
        with (root / "ops/runtime/component_ids.inc").open("x", encoding="utf-8") as stream:
            for path in sorted(root.glob("_wire_*.inc")):
                stream.write(path.read_text(encoding="utf-8") + "\n")
        for path in (sdk / "providers/compute").glob("*.py"):
            if path.name != "__init__.py":
                shutil.copyfile(path, root / "tasks" / path.name)
        for directory in [product / "ops", *(ROOT / "operators" / name / "native"
                                             for name in BUILD_HELPERS.FULL.components)]:
            for pattern in (("runtime/*.h", "runtime/*.hpp", "common/*.h") if directory == product / "ops"
                            else BUILD_HELPERS.FULL.recipes[directory.parent.name].get("installed_headers", ())):
                for header in directory.glob(pattern):
                    destination = root / "ops" / header.relative_to(directory)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(header, destination)


class BinaryDistribution(Distribution):
    """Keep native wheel tags specific to the actual Python ABI and Host platform."""

    def has_ext_modules(self) -> bool:
        """Return true because published wheels contain native extensions."""
        return True


setup(
    name="hyper-multicore",
    version=info["artifact_version"] if info else COMPONENT_VERSION,
    description="Huawei Ascend SuperNode Megakernel Development Framework Based on Heterogeneous Multi-Core Scheduling",
    long_description=(ROOT / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    url="https://github.com/mindspore-ai/hyper-multicore",
    license="Apache-2.0",
    license_files=["LICENSE", "Third_Party_Open_Source_Software_Notice"],
    python_requires=BUILD_HELPERS.PYTHON_REQUIRES,
    packages=["hyper_multicore"],
    package_dir={"hyper_multicore": "sdk"} if info else {},
    install_requires=get_install_requires(),
    scripts=["sdk/tools/hyper_multicore_set_env.bash", "sdk/tools/hyper_multicore_build_info"],
    include_package_data=False,
    cmdclass={"build_py": BuildPy},
    distclass=BinaryDistribution,
)
