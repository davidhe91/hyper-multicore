# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Ship the offline API and the optional native compiler inputs together."""
from pathlib import Path
import shutil

from setuptools import setup
from setuptools.command.build_py import build_py


class NativeAssets(build_py):
    """Do not scan the parent checkout, generated build trees or operator workspaces."""

    def run(self):
        super().run()
        root = Path(__file__).resolve().parent
        target = Path(self.build_lib) / "hmc_sdk_native"
        if target.exists():
            shutil.rmtree(target)
        import runpy
        runpy.run_path(str(root / "_assets.py"))["copy_assets"](root, target)
        for name in ("templates", "examples"):
            shutil.copytree(root / name, target / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        # Keep the documentation navigable in an extracted development wheel.
        for name in ("test_public_api.py", "test_writer.py", "test_resolve.py", "conftest.py",
                     "runtime_bounds.cpp", "fixtures/scale/component.toml"):
            destination = target / "tests" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / "tests" / name, destination)


setup(cmdclass={"build_py": NativeAssets})
