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
"""Project existing Gate sources into a component without importing the training package."""

import json
from pathlib import Path
import shutil
import sys

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from hmc_sdk import FrameworkVariant, Provider, load_component, resolve

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "hyper_multicore"


def _project(root):
    """Only this transition adapter knows the legacy locations of the Gate inputs."""
    root.mkdir()
    shutil.copyfile(HERE / "component.toml", root / "component.toml")
    with (root / "component.toml").open("rb") as stream:
        sources = tomllib.load(stream)["sources"]
    overrides = {"__init__.py": HERE / "exports.py", "torch/ops.py": SOURCE / "torch/gate.py",
                 "torch/_checks.py": HERE / "checks.py"}
    core = HERE.parents[1] / "sdk/src/hmc_sdk/core"
    for name in sources["python"]:
        if Path(name).parent == Path("scheduler/_core"):
            overrides[name] = core / Path(name).name
    inputs = [*sources["python"], *sources["torch"], "torch/csrc/cached_op_api.h",
              "ops/runtime/aiv_pipeline_worker.h", "ops/runtime/cycle_trace_recorder.h",
              "ops/runtime/task_tensor_dump.h", "ops/runtime/runtime_config.hpp",
              "ops/runtime/runtime_storage_bounds.h"]
    inputs.extend(name for name in sources["include_dirs"] if name not in {"ops/runtime", "torch/csrc"})
    for name in inputs:
        source = overrides.get(name, SOURCE / name)
        target = root / name
        if (not target.resolve().is_relative_to(root.resolve()) or ".." in Path(name).parts
                or not source.resolve().is_relative_to(HERE.parents[1])):
            raise ValueError(f"Invalid component input: {name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, target, symlinks=True, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copyfile(source, target)
    return load_component(root)


def _host_inputs(plan):
    """Classify host translation units and contribute the locked provider."""

    host = [Path(name).relative_to("ops") for _, name in plan.host_sources]
    api = [path for path in host if path.parent.name == "op_api"]
    api.append(Path("hyper_mega_gate_grad/op_host/op_api/linear_index/linear_index.cpp"))
    headers = [path.with_suffix(".h") for path in api if path.name.startswith("aclnn_")]
    host_dirs = sorted({path.parent.parent for path in headers})
    return {
        "HP_API_DIRS": [path / "op_api" for path in host_dirs],
        "HP_PROTO_DIRS": host_dirs,
        "HP_TILING_DIRS": host_dirs,
        "OP_SCHEMA_SOURCES": [p for p in host if p.name.endswith(("_def.cpp", "_infershape.cpp"))],
        "OP_TILING_SOURCES": [p for p in host if p.name.endswith("_tiling.cpp")],
        "ACLNN_SOURCES": api,
        "HP_ACLNN_HEADERS": headers,
    }


def _generate(plan, root):
    """Translate the validated closure into CANN and Torch source lists."""
    component, = plan.components
    lines = []
    for key, paths in _host_inputs(plan).items():
        values = " ".join('"$' + '{HP_MULTICORE_SOURCE_ROOT}/' + str(path) + '"' for path in paths)
        lines.append(f"set({key} {values})")
    lines.append("set(HP_KERNEL_TYPES " + " ".join(plan.host_entries) + ")")
    for program in component.programs:
        source, = program.device_sources
        kernel = Path(source).relative_to("ops")
        lines.append(f"set(HP_KERNEL_DIR_{program.host_entry} {kernel.parent})")
        lines.append(f"set(HP_KERNEL_FILE_{program.host_entry} {kernel.name})")
    lines.append('set(HP_COMPONENT_DIR "${CMAKE_CURRENT_LIST_DIR}/component")')
    torch = ['"${HP_COMPONENT_DIR}/' + path + '"' for path in component.sources.torch]
    lines.append("set(HP_TORCH_SOURCES " + " ".join(torch) + ")")
    (root.parent / "selected.cmake").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Resolve before fetching providers or running a compiler."""
    work = Path(sys.argv[1])
    request = json.loads(sys.argv[2])
    root = work / "component"
    component = _project(root)
    pin = request["pin"]
    provider = Provider("linear_index", pin["commit"], pin["git_archive_tar_sha256"], component.targets)
    variants = [FrameworkVariant(**item) for item in request["variants"]]
    plan = resolve([component], request["targets"], lock=[provider], variants=variants,
                   toolchain=request["toolchain"])
    _generate(plan, root)
    (work / "plan.json").write_text(plan.to_json(), encoding="utf-8")


if __name__ == "__main__":
    main()
