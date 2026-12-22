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
"""Compile a selected product using the existing vendor toolchain."""

from argparse import Namespace
import hashlib
import json
from pathlib import Path
import shutil
import sys

from . import assemble_multicore_source as assembly
from .build_state import BuildContext
from .products import FULL, facade_files
from .build_workspace import framework_slot


def _provider_pins(args: Namespace) -> dict:
    """Select only locked inputs used by these operators and architectures."""
    return assembly.provider_pins(args.product.requirements(args.architectures))


def prepare_plan(args: Namespace, run: BuildContext, directory: Path, identities: list[dict],
                 env: dict) -> tuple[dict, dict]:
    """Run the repository SDK in a build-only process, with no application imports."""
    pins = _provider_pins(args)
    variants = [{"name": framework_slot(record), "torch_release": record["torch_release"],
                 "pta_release": record["pta_release"], "torch_cxx11_abi": record["torch_cxx11_abi"]}
                for record in identities]
    request = {"targets": list(args.architectures), "pins": pins, "components": args.product.components,
               "variants": variants,
               "toolchain": identities[0]["cann_version"]}
    script = run.root / "sdk" / "plan.py"
    run.commands([sys.executable, str(script), str(directory), json.dumps(request)], label="component-plan",
                 env={**env, "PYTHONPATH": str(run.root / "sdk/src")})
    shutil.copyfile(directory / "plan.json", run.directory / "build-plan.json")
    plan = json.loads((directory / "plan.json").read_text(encoding="utf-8"))
    components = plan["components"]
    requires = {p["name"] for target in plan["targets"] for p in target["providers"]}
    names = tuple(sorted(c["name"] for c in components))
    if names != tuple(sorted(args.product.components)) or requires != set(pins):
        raise ValueError("Plan disagrees with selected component or provider inventory")
    entries = {program["device_entry"] for item in components for program in item["programs"]}
    expected = set().union(*(args.product.kernels_for(arch) for arch in args.architectures))
    if entries != expected:
        raise ValueError("Plan disagrees with selected kernel inventory")
    return plan, pins


def check_adapter(python: Path, run: BuildContext, common: Path, payload: Path, env: dict, identifier: str) -> None:
    """Run the selected product checks against the actual binary for every framework variant."""
    code = (
        "import runpy,sys,torch,torch_npu; "
        "torch.ops.load_library(sys.argv[1]); "
        "runpy.run_path(sys.argv[2])['check_adapter']()"
    )
    run.commands([str(python), "-c", code, str(payload / "libhyper_multicore_torch.so"),
                  str(common / "torch/_checks.py")], label=f"load-{identifier}", env=env)


def _facade_files(component: Path):
    """Preserve the full distribution's existing entrypoints and public headers."""
    files = facade_files()
    patterns = ["runtime/*.h", "runtime/*.hpp", "runtime/core/*.h", "runtime/core/*.hpp",
                "runtime/component_ids.inc", "common/*.h"]
    for recipe in FULL.recipes.values():
        patterns.extend(recipe.get("installed_headers", ()))
    for pattern in patterns:
        for path in (component / "ops").glob(pattern):
            files[path.relative_to(component).as_posix()] = path
    return files


def stage_python(plan: dict, directory: Path, common: Path, *, full: bool = False) -> None:
    """Use the same frozen component inventory for both full and standalone wheels."""
    component = directory / "component"
    files = {}
    for item in plan["components"]:
        resources = set(item["runtime_files"])
        for name, digest in item["file_hashes"]:
            if name not in resources:
                continue
            source = component / name
            if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Changed runtime input: {name}")
            files[name] = source
    if full:
        files.update(_facade_files(component))
    for name, source in sorted(files.items()):
        if (common / name).exists():
            raise ValueError(f"Runtime file collides with an existing payload resource: {name}")
        (common / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, common / name)
