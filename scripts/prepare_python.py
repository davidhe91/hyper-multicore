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
"""Materialize a host-only development package using the native build's exact plan and staging rules."""

import argparse
import os
from pathlib import Path
import importlib.util
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Never mix host-only sources with a compiled installation."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("directory", type=Path, help="New or empty import directory")
    parser.add_argument("--ops", help="Comma-separated components (default: product catalog)")
    parser.add_argument("--link", action="store_true", help="Link unchanged Python files to this checkout")
    options = parser.parse_args()
    target = options.directory.resolve()
    target.mkdir(parents=True, exist_ok=True)
    if any(target.iterdir()):
        parser.error("Choose an empty directory")
    os.environ["HP_BUILD_PRODUCT_FILE"] = str(ROOT / "packaging/product.toml")
    spec = importlib.util.spec_from_file_location(
        "_hyper_multicore_bootstrap", ROOT / "sdk/_build/_hyper_multicore_bootstrap.py")
    bootstrap = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = bootstrap
    spec.loader.exec_module(bootstrap)
    load = bootstrap.load_module
    controller = load("build_controller")
    selected = load("selected")
    args = controller.parse_arguments(["--ops", options.ops] if options.ops is not None else [])
    args.link_sources = options.link
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        run = controller.BuildContext(ROOT, work)
        plan, _ = selected.prepare_plan(args, run, work, [], dict(os.environ))
        selected.stage_python(plan, work, target / "hyper_multicore", link_sources=options.link)


if __name__ == "__main__":
    main()
