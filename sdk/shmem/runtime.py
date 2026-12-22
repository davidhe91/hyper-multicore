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
"""Component extensions for the optional communication runtime."""

from collections.abc import Callable

from hyper_multicore import _collective as collective
from hyper_multicore._native_manifest import SHMEM_DEPENDENCIES, select_shmem_backend
from . import _lifecycle
from ._api import _put_sdma as put_sdma
from ._comm.lease import RuntimeLease
from ._comm.options import ShmemTaskPartition, ShmemTransferEngine, ShmemTransferOptions, set_transfer_engine
from ._comm.peers import PeerWorkers, rank_order, validate_channel_owners
from ._comm.streams import PeerStreamBatch
from ._lifecycle import (
    _AllocationReplacement as AllocationReplacement,
    _AllocationSpec as AllocationSpec,
    _RestartResult as RestartResult,
)
from ._transport import requested_transport, runtime_transport

__all__ = [
    "collective", "RuntimeLease", "PeerWorkers", "PeerStreamBatch", "rank_order", "validate_channel_owners",
    "ShmemTaskPartition", "ShmemTransferEngine", "ShmemTransferOptions", "set_transfer_engine",
    "requested_transport", "runtime_transport", "put_sdma", "AllocationReplacement", "AllocationSpec",
    "RestartResult", "restart", "is_healthy", "SHMEM_DEPENDENCIES", "select_shmem_backend",
]


def is_healthy() -> bool:
    """Whether the active runtime can continue serving its existing allocations."""
    return _lifecycle._runtime_is_healthy()  # pylint: disable=protected-access


def restart(*, heap_size_bytes: int, replacements: tuple[AllocationReplacement, ...],
            preflight_hook: Callable[[], object]) -> RestartResult:
    """Collectively replace the full allocation set of the sole runtime owner."""
    from . import _restart  # pylint: disable=import-outside-toplevel
    return _restart(heap_size_bytes=heap_size_bytes, replacements=replacements, preflight_hook=preflight_hook)
