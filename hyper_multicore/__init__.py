# Copyright 2026 Huawei Technologies Co., Ltd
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
"""Expose the full product from a source checkout without importing the build SDK."""

from functools import lru_cache
from pathlib import Path

_root = Path(__file__).resolve().parents[1]
__path__.extend(str(_root / name) for name in ("sdk", "sdk/adapters"))
__path__.extend(str(_root / "operators" / name / "python") for name in ("mega_gate", "mega_mhc", "mega_moe"))

from .api import __all__, __getattr__  # noqa: E402  # pylint: disable=wrong-import-position


@lru_cache(maxsize=1)
def _task_index():
    """Read developer declarations only in a source checkout. Wheels embed the same index."""
    # Delay the source-only parser until a registered graph is requested.
    try:
        import tomllib  # pylint: disable=import-outside-toplevel
    except ModuleNotFoundError:
        import tomli as tomllib  # pylint: disable=import-outside-toplevel
    from ._wire import task_index  # pylint: disable=import-outside-toplevel

    tasks = {}
    for directory in map(Path, __path__):
        if directory.name == "python":
            with (directory.parent / "component.toml").open("rb") as stream:
                component = tomllib.load(stream)
                for program in component["programs"]:
                    program.setdefault("targets", component["targets"])
                tasks.update(task_index(component["programs"]))
    return tasks
