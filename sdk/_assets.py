# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Ship the offline API and the optional native compiler inputs together."""
from pathlib import Path
import shutil


def copy_assets(root: Path, target: Path):
    """Copy the native compiler and runtime templates."""
    target.mkdir()
    for name in ("_build", "adapters", "cmake", "diagnostics", "modules", "native",
                 "ops", "scheduler", "shmem", "tasks", "tools"):
        shutil.copytree(root / name, target / name, ignore=shutil.ignore_patterns(
            "__pycache__", "*.pyc", "*.so", ".pytest_cache", ".git", "lib", "build"))
    for name in ("build.sh", "checks.py.in", "exports.py.in", "plan.py", "set_env.bash",
                 "LICENSE", "Third_Party_Open_Source_Software_Notice", "README.md"):
        shutil.copyfile(root / name, target / name)
    for path in root.glob("_*.py"):
        shutil.copyfile(path, target / path.name)
