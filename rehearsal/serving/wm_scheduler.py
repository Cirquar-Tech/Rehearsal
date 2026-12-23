# Copyright 2026 Cirquar Technologies
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Allocate complete WM requests on one event loop, before any video is sent."""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from random import Random

from rehearsal.serving.client import Endpoint, InferenceError


@dataclass
class _Engine:
    index: int
    node: str
    protocols: tuple[str, ...]
    wave: int
    capacity: int
    branches: int = 0
    body_bytes: int = 0
    last_pick: int = 0


@dataclass
class _Request:
    candidates: list[_Engine]
    node: str
    branches: int
    body_bytes: int
    queued_at: float
    assignment: asyncio.Future[_Engine]
    expiry: asyncio.TimerHandle
    claimed: bool = False


class WMScheduler:
    """One capacity record per engine, shared by every eligible policy.

    A reservation consumes capacity from assignment until cancellation or
    completion. After claim, only the executing engine can release it.
    """

    def __init__(
        self,
        endpoints: Sequence[Endpoint],
        routes: Sequence[Sequence[int]],
        policy_nodes: Sequence[str],
        *,
        max_bytes: int,
        policy: str,
    ):
        self._max_bytes = max_bytes
        self._policy = policy
        self._rng = Random()
        self._sequence = 0
        engines = [
            _Engine(
                i,
                ep.node,
                ep.protocols,
                ep.replicas * ep.micro_batch,
                ep.capacity or ep.replicas * ep.micro_batch,
            )
            for i, ep in enumerate(endpoints)
        ]
        self._routes = {
            i: (node, [engines[e] for e in route])
            for i, (node, route) in enumerate(zip(policy_nodes, routes, strict=True))
        }
        self._waiting: dict[str, _Request] = {}
        self._assigned: dict[str, _Request] = {}
        self._idle = asyncio.Event()
        self._idle.set()
        self._accepting = False
        self._metrics = Counter()

    def open(self):
        if not self._idle.is_set():
            raise InferenceError("The previous WM phase has not drained.")
        self._accepting = True

    async def drain(self):
        self._accepting = False
        await self._idle.wait()

    def abort(self):
        self._accepting = False
        # Remove waiters first, so returning a grant cannot admit new work.
        for rid in list(self._waiting):
            self.cancel(rid)
        for rid in list(self._assigned):
            self.cancel(rid)

    async def reserve(
        self,
        rid: str,
        policy_id: int,
        protocol: str,
        branches: int,
        body_bytes: int,
        remaining_s: float,
    ) -> int:
        if not self._accepting:
            raise InferenceError("WM scheduling is closed for this phase.")
        if remaining_s <= 0:
            raise TimeoutError
        if rid in self._waiting or rid in self._assigned:
            raise InferenceError("Duplicate in-flight WM request.")
        node, engines = self._routes[policy_id]
        candidates = [
            e
            for e in engines
            if 0 < branches <= e.capacity
            and (not e.protocols or protocol in e.protocols)
        ]
        if not candidates or not 0 < body_bytes <= self._max_bytes:
            raise InferenceError(
                "No WM engine can accept this protocol and batch size."
            )
        loop = asyncio.get_running_loop()
        queued = loop.time()
        request = _Request(
            candidates,
            node,
            branches,
            body_bytes,
            queued,
            loop.create_future(),
            loop.call_at(queued + remaining_s, self.cancel, rid),
        )
        self._idle.clear()
        # A new arrival cannot free capacity for an earlier waiter.
        if not self._assign(rid, request):
            self._waiting[rid] = request
            self._metrics["queued_count"] += 1
        try:
            return (await request.assignment).index
        except asyncio.CancelledError:
            self.cancel(rid)
            raise

    def _pick(self, request: _Request) -> _Engine | None:
        choices = [
            e
            for e in request.candidates
            if e.branches + request.branches <= e.capacity
            and e.body_bytes + request.body_bytes <= self._max_bytes
        ]
        if not choices:
            return None
        local = [e for e in choices if e.node == request.node]
        if any(e.branches < e.wave for e in local):
            choices = local
        if self._policy == "round_robin":
            return min(choices, key=lambda e: e.last_pick)
        if self._policy == "power_of_two" and len(choices) > 2:
            choices = self._rng.sample(choices, 2)
        return min(
            choices,
            key=lambda e: (
                (e.branches + request.branches) / e.wave,
                e.node != request.node,
                e.last_pick,
            ),
        )

    def _assign(self, rid: str, request: _Request) -> bool:
        # No await between selection and reservation.
        engine = self._pick(request)
        if engine is None:
            return False
        self._sequence += 1
        engine.last_pick = self._sequence
        engine.branches += request.branches
        engine.body_bytes += request.body_bytes
        self._assigned[rid] = request
        request.assignment.set_result(engine)
        wait = asyncio.get_running_loop().time() - request.queued_at
        self._metrics["requests"] += 1
        self._metrics["branches"] += request.branches
        self._metrics["queue_wait_time"] += wait
        self._metrics["queue_wait_max"] = max(wait, self._metrics["queue_wait_max"])
        return True

    def claim(self, rid: str, engine_id: int):
        request = self._assigned.get(rid)
        if (
            request is None
            or request.assignment.result().index != engine_id
            or request.claimed
        ):
            raise InferenceError("Missing or invalid WM reservation.")
        if request.expiry.when() <= asyncio.get_running_loop().time():
            self.cancel(rid)
            raise TimeoutError
        request.expiry.cancel()
        request.claimed = True

    def finish(self, rid: str, engine_id: int):
        request = self._assigned.get(rid)
        if request is None:
            return
        if not request.claimed or request.assignment.result().index != engine_id:
            raise InferenceError("Only the executing WM engine can finish a batch.")
        self._release(rid)

    def cancel(self, rid: str):
        request = self._waiting.pop(rid, None)
        if request is not None:
            request.expiry.cancel()
            if not request.assignment.done():
                request.assignment.set_exception(
                    TimeoutError("WM reservation expired or revoked.")
                )
            if not self._waiting and not self._assigned:
                self._idle.set()
        else:
            request = self._assigned.get(rid)
            if request is None or request.claimed:
                return
            request.expiry.cancel()
            self._release(rid)
        self._metrics["cancelled"] += 1

    def _release(self, rid: str):
        request = self._assigned.pop(rid)
        engine = request.assignment.result()
        engine.branches -= request.branches
        engine.body_bytes -= request.body_bytes
        # Scan in arrival order. A large batch must not block smaller ones.
        for key, waiter in list(self._waiting.items()):
            if not waiter.assignment.cancelled() and self._assign(key, waiter):
                del self._waiting[key]
        if not self._waiting and not self._assigned:
            self._idle.set()

    def take_metrics(self) -> dict[str, float]:
        metrics = {
            f"perf/rollout/wm_router/{key}": float(value)
            for key, value in self._metrics.items()
        }
        self._metrics.clear()
        return metrics
