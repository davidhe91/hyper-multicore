# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Use the same wheel builder as standalone SDK projects."""
import os
from pathlib import Path
import runpy

os.environ["HP_BUILD_RELEASE_FILE"] = str(Path(__file__).resolve().parent / "packaging/release.toml")
runpy.run_path(str(Path(__file__).resolve().parent / "sdk/_build/distribution.py"), run_name="__main__")
