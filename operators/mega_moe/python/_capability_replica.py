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
"""Validate the current and legacy replica bridge layouts."""

from collections.abc import Callable
from pathlib import Path

HOT_REPLICA_HOST_PLANNER = "host/_replica_host.so"
HOT_REPLICA_BF16_TARGETS = {
    "arch22": ("ascend910_93", "hot_replica"),
}


LEGACY_NAMES = ("HOT_REPLICA_HOST_PLANNER", "HOT_REPLICA_BF16_TARGETS", "hot_replica_bf16_paths")
VARIANT_KEYS = tuple(key for _, key in HOT_REPLICA_BF16_TARGETS.values())


def hot_replica_bf16_paths(identifier: str, backend: str) -> dict[str, str]:
    """Describe one architecture's BF16 replica bank and Torch bridge."""
    return {
        "soc": HOT_REPLICA_BF16_TARGETS[backend][0],
        "kernels": f"shmem/lib/{backend}/hot_replica/libhmc_hot_replica_kernels.so",
        "bridge": f"adapters/{identifier}/shmem/{backend}/hot_replica/_hot_replica_shared_bridge.so",
        "planner": HOT_REPLICA_HOST_PLANNER,
    }


def validate(root: Path, variant: dict, backends: dict, resource_path: Callable) -> None:
    """Validate selected artifacts without loading the training package."""
    for backend, (_, key) in HOT_REPLICA_BF16_TARGETS.items():
        replica = variant.get(key)
        if replica is not None:
            _validate_replica_adapter(root, variant["id"], backend, backends.get(backend, {}), replica, resource_path)


def _validate_replica_adapter(root: Path, identifier: str, backend: str, architecture: dict, replica: dict,
                              resource_path) -> None:
    """Check the replica payload, including the supported older manifest layouts."""
    expected = hot_replica_bf16_paths(identifier, backend)
    if isinstance(replica, dict):
        # Older compatible adapters can omit the native planner and package the legacy allocator instead.
        legacy_planner = f"adapters/{identifier}/shmem/{backend}/hot_replica/_replica_host.so"
        if replica.get("planner") == legacy_planner:
            expected["planner"] = legacy_planner
        elif "planner" not in replica:
            expected.pop("planner")
            if backend == "arch22" and "allocator" in replica:
                expected["allocator"] = f"adapters/{identifier}/shmem/arch22/hot_replica/_a3_allocator.so"
    if replica != expected or expected["soc"] not in architecture.get("soc_list", []):
        raise ValueError("Invalid HotReplica adapter capability or artifact paths")
    for key in (key for key in expected if key != "soc"):
        path = resource_path(root, expected[key])
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing HotReplica artifact: {key}")
