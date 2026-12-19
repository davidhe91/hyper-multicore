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
"""Compile a selected fixed-pipeline product using the existing vendor toolchain."""

from argparse import Namespace
import json
from pathlib import Path
import shutil
import sys

from . import prepare_dependencies
from ._bootstrap import load_module
from .build_publication import validate_elf
from .build_state import BuildContext
from .build_workspace import framework_slot
from .soc_selection import ARCHITECTURES


def _prepare_plan(args, run, directory, identities, env):
    """Run the repository SDK in a build-only process, with no application imports."""
    revision = prepare_dependencies.dependency_revisions(
        prepare_dependencies.load_dependency_locks()["ops_nn"])["common"]
    variants = [{"name": framework_slot(record), "torch_release": record["torch_release"],
                 "pta_release": record["pta_release"], "torch_cxx11_abi": record["torch_cxx11_abi"]}
                for record in identities]
    request = {"targets": list(args.architectures), "pin": revision, "variants": variants,
               "toolchain": identities[0]["cann_version"]}
    script = run.root / "operators" / args.component / "plan.py"
    run.commands([sys.executable, str(script), str(directory), json.dumps(request)], label="component-plan",
                 env={**env, "PYTHONPATH": str(run.root / "sdk/src")})
    shutil.copyfile(directory / "plan.json", run.directory / "build-plan.json")
    plan = json.loads((directory / "plan.json").read_text(encoding="utf-8"))
    component, = plan["components"]
    if (component["name"],) != args.product.components or component["requires"] != ["linear_index"]:
        raise ValueError("Plan disagrees with selected component or provider inventory")
    if {program["device_entry"] for program in component["programs"]} != set(args.product.kernels):
        raise ValueError("Plan disagrees with selected kernel inventory")
    return plan, revision


def _assemble(run, directory, revision):
    """Export only the locked LinearIndex host implementation, without applying any patches."""
    source = run.native / "deps/ops_nn/src"
    prepare_dependencies.prepare_revision(revision, source)
    upstream = "index/linear_index/op_host/op_api"
    destination = directory / "component/ops/hyper_mega_gate_grad/op_host/op_api/linear_index"
    destination.mkdir()
    for filename in ("linear_index.cpp", "linear_index.h"):
        contents = run.commands(["git", "-C", str(source), "show", f"{revision['commit']}:{upstream}/{filename}"],
                                label=f"export-{filename}", capture=True)
        (destination / filename).write_text(contents, encoding="utf-8")
    ops = directory / "component/ops"
    for kernel in ops.glob("*/op_kernel"):
        shutil.copytree(ops / "runtime", kernel / "runtime")


def _vendor(run, directory, arch, jobs, env):
    """Build Host and Device against the same selected source lists."""
    spec = ARCHITECTURES[arch]
    work = directory / arch
    stage = work / "stage"
    soc = spec["compile_soc"]
    configure = [
        "cmake", "-S", str(run.root / "hyper_multicore/cmake/vendor"), "-B", str(work),
        "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
        f"-DASCEND_CANN_PACKAGE_PATH={env['ASCEND_HOME_PATH']}", f"-DASCEND_COMPUTE_UNIT={soc}",
        f"-DHP_MULTICORE_REGISTERED_SOCS={';'.join(spec['soc_series'])}",
        f"-DASCEND_PYTHON_EXECUTABLE={sys.executable}",
        f"-DHP_MULTICORE_SOURCE_ROOT={directory / 'component/ops'}", f"-DHP_VENDOR_STAGE_ROOT={stage}",
        f"-DHP_SELECTED_SOURCES={directory / 'selected.cmake'}",
    ]
    run.commands(configure, label=f"configure-{arch}", env=env)
    compile_command = ["cmake", "--build", str(work), "--parallel", str(jobs)]
    run.commands(compile_command, label=f"host-{arch}", env=env)
    run.commands([*compile_command, "--target", "binary"], label=f"device-{arch}", env=env)
    run.commands(["cmake", "--install", str(work)], label=f"install-{arch}", env=env)
    return soc, stage / "packages/vendors/hyper_multicore_nn"


def check_adapter(python: Path, run: BuildContext, common: Path, payload: Path, env: dict, identifier: str) -> None:
    """Run the selected product checks against the actual binary for every framework variant."""
    code = (
        "import runpy,sys,torch,torch_npu; "
        "torch.ops.load_library(sys.argv[1]); "
        "runpy.run_path(sys.argv[2])['check_adapter']()"
    )
    run.commands([str(python), "-c", code, str(payload / "libhyper_multicore_torch.so"),
                  str(common / "torch/_checks.py")], label=f"load-{identifier}", env=env)


def build_selected(args: Namespace, run: BuildContext, directory: Path, identities: list[dict], env: dict) -> Path:
    """Build the communication-free Gate product and merge all requested architectures."""
    plan, revision = _prepare_plan(args, run, directory, identities, env)
    _assemble(run, directory, revision)
    inputs = [_vendor(run, directory, target["target"], args.jobs, env) for target in plan["targets"]]
    common = directory / "payload"
    vendor = common / "lib/vendors/hyper_multicore_nn"
    load_module("merge_multicore_vendors").merge_vendors(
        inputs, vendor, {soc: plan["fingerprint"] for soc, _ in inputs}, args.soc_list.split(","))
    for library in vendor.rglob("*.so"):
        validate_elf(library, identities[0]["host_arch"], run.commands, env)
    shutil.copyfile(run.root / "hyper_multicore/set_env.bash", common / "lib/set_env.bash")
    component, = plan["components"]
    for name, _ in component["file_hashes"]:
        if name.endswith(".py"):
            (common / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(directory / "component" / name, common / name)
    return common
