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
"""Bound auxiliary transfer streams without choosing a framework or issuing a transfer."""
from collections.abc import Callable
from typing import Any


class PeerStreamBatch:
    """One publication using a caller-owned stream pool and a shared start event."""

    def __init__(self, streams: list, limit: int, ready: Any, create_stream: Callable[[], Any]) -> None:
        """Retain no peers between batches. The caller owns the streams across publications."""
        if limit < 1:
            raise ValueError("A transfer batch requires a positive stream limit")
        self._streams = streams
        self._limit = limit
        self._ready = ready
        self._create = create_stream
        self._copies = {}

    def for_peer(self, peer: int) -> Any:
        """Order reads after the start event exactly once on each participating stream."""
        if peer not in self._copies:
            lane = len(self._copies) % self._limit
            if lane == len(self._streams):
                self._streams.append(self._create())
            self._copies[peer] = self._streams[lane]
            if len(self._copies) <= self._limit:
                self._streams[lane].wait_event(self._ready)
        return self._copies[peer]

    def record_completion(self, create_event: Callable[[], Any]) -> tuple:
        """Fence only used streams, including after partial submission failure."""
        events = []
        for stream in self._streams[:min(len(self._copies), self._limit)]:
            done = create_event()
            done.record(stream)
            events.append(done)
        return tuple(events)
