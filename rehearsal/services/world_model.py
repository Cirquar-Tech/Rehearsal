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

"""The world model as a service: one branch's chunk in, its imagined frames out.

:class:`LocalWorldModelService` batches branches' requests into
``BaseWorldModel.rollout`` calls and splits each output back per branch.
Batching cannot change a branch's frames: a world model draws each branch's
noise from that branch's own seed (its context's rollout chunk index) and
reads no batch-level request metadata.
"""

from __future__ import annotations

import asyncio
import math
import time
import uuid
from collections import Counter, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields
from typing import Any

import torch

from rehearsal.core.reward import REWARD_STATE
from rehearsal.core.world_model import BaseWorldModel, WorldModelRolloutRequest
from rehearsal.core.world_model_io import (
    EMBODIMENT,
    ROLLOUT_CHUNK_INDEX,
    WorldModelContext,
    index_nested,
)
from rehearsal.rollout.episode import step_tensor
from rehearsal.services.executor import BatchedService
from rehearsal.serving import wire
from rehearsal.serving.client import Endpoint, InferenceClient, InferenceError
from rehearsal.serving.http_host import node_id
from rehearsal.serving.wm_http import STEP_PATH, unpack_steps
from rehearsal.serving.wm_router import PolicyRoute, RouterClient


@dataclass
class WorldModelStep:
    """What the world model imagined for one branch's chunk.

    Attributes:
        observations: The generated frames, each with a leading batch axis of
            one; the last is the observation after the chunk.
        next_context: The branch's context after the chunk.
        rewards: Per-action rewards ``[W]`` if the world model scores, else
            ``None`` (a reward model scores instead).
        terminations: Per-action terminations ``[W]``, or ``None``.
        truncations: Per-action truncations ``[W]``, or ``None``.
    """

    observations: list[dict[str, Any]]
    next_context: WorldModelContext
    rewards: torch.Tensor | None = None
    terminations: torch.Tensor | None = None
    truncations: torch.Tensor | None = None


@dataclass(frozen=True)
class WorldModelTransport:
    """Policy-side request limits, separate from the engine's service batches."""

    max_in_flight: int | None
    routing: str
    request_timeout_s: float
    max_bytes: int
    max_response_bytes: int

    @classmethod
    def from_config(cls, config):
        return cls(**{field.name: config[field.name] for field in fields(cls)})

    def validate(self) -> None:
        budgets = [self.max_bytes, self.max_response_bytes]
        if self.max_in_flight is not None:
            budgets.append(self.max_in_flight)
        if not all(type(x) is int and x > 0 for x in budgets):
            raise ValueError(
                "WM max_in_flight, max_bytes and max_response_bytes must be positive integers."
            )
        if (
            type(self.request_timeout_s) not in (int, float)
            or not 0 < self.request_timeout_s < math.inf
        ):
            raise ValueError("WM request_timeout_s must be positive and finite.")
        if self.routing not in ("least_in_flight", "power_of_two", "round_robin"):
            raise ValueError("Unknown WM routing policy.")


@dataclass
class _Pending:
    context: WorldModelContext
    actions: torch.Tensor
    future: asyncio.Future
    branch_id: str
    seed: int
    deadline: float


class WorldModelClient:
    """Coalesce compatible requests from one event-loop turn without an extra timer."""

    def __init__(
        self,
        endpoints: Sequence[Endpoint],
        *,
        options: WorldModelTransport,
        consumers: Sequence[int] = (),
        route: PolicyRoute | None = None,
    ) -> None:
        self._timeout = options.request_timeout_s
        self._max_bytes = options.max_bytes
        self._bytes = 0
        self._available = asyncio.Condition()
        self._metrics = Counter()
        self._latencies = deque(maxlen=8192)
        self._closed = False
        self._pending: dict[str, list[_Pending]] = {}
        self._tasks: dict[asyncio.Task, list[_Pending]] = {}
        self._router = None
        self._reserve_time = 0.0
        if not endpoints:
            self._http = None
            return
        shares = consumers or (1,) * len(endpoints)
        if len(shares) != len(endpoints) or min(shares) < 1:
            raise ValueError("Each WM endpoint needs its number of policy consumers.")
        capacities = [ep.capacity or ep.replicas * ep.micro_batch for ep in endpoints]
        self.max_in_flight = options.max_in_flight or math.ceil(
            math.fsum(size / n for size, n in zip(capacities, shares, strict=True))
        )
        self._slots = asyncio.Semaphore(self.max_in_flight)
        self._fanout = math.ceil(math.fsum(1 / n for n in shares))
        self._batch = min(
            min(capacities),
            self.max_in_flight,
            min(ep.micro_batch for ep in endpoints),
        )
        if route is not None:
            self._router = RouterClient(route.router, timeout=self._timeout)
            self._policy_id = route.policy_id
            self._targets = dict(zip(route.engines, endpoints, strict=True))
        self._http = InferenceClient(
            endpoints,
            node=node_id(),
            timeout=self._timeout,
            max_in_flight=self.max_in_flight,
            max_bytes=options.max_bytes,
            max_response_bytes=options.max_response_bytes,
            policy=options.routing,
        )

    async def step(
        self,
        context: WorldModelContext,
        policy_actions: torch.Tensor,
        *,
        branch_id: str = "",
        seed: int = 0,
    ) -> WorldModelStep:
        if self._http is None:
            raise RuntimeError("No world-model worker was assigned for rollout.")
        # Determine the batch key before reserving a slot.
        key = context.metadata[EMBODIMENT]
        if not isinstance(key, str):
            raise ValueError("Expected a string WM embodiment ID.")
        loop = asyncio.get_running_loop()
        started = time.monotonic()
        deadline = loop.time() + self._timeout
        try:
            async with asyncio.timeout_at(deadline):
                await self._slots.acquire()
                self._metrics["admission_time"] += time.monotonic() - started
                if self._closed:
                    self._slots.release()
                    raise InferenceError("WM client is closed.")
                if REWARD_STATE in context.metadata:
                    context = context.with_metadata(context.metadata)
                    del context.metadata[REWARD_STATE]
                future = loop.create_future()
                if not self._pending:
                    loop.call_soon(self._flush)
                self._pending.setdefault(key, []).append(
                    _Pending(context, policy_actions, future, branch_id, seed, deadline)
                )
                return await future
        except TimeoutError:
            self._metrics["branch_timeouts"] += 1
            raise
        except asyncio.CancelledError:
            self._metrics["branch_cancelled"] += 1
            raise
        finally:
            self._latencies.append(time.monotonic() - started)

    def _flush(self):
        pending, self._pending = self._pending, {}
        for protocol, group in pending.items():
            rows = [item for item in group if not item.future.done()]
            for _ in range(len(group) - len(rows)):
                self._slots.release()
            if not rows:
                continue
            # Share parallelism across policies without fragmenting every micro-batch.
            count = min(
                len(rows), max(self._fanout, math.ceil(len(rows) / self._batch))
            )
            width, extra = divmod(len(rows), count)
            start = 0
            for i in range(count):
                stop = start + width + (i < extra)
                batch = rows[start:stop]
                start = stop
                task = asyncio.create_task(self._send(protocol, batch))
                self._tasks[task] = batch
                task.add_done_callback(self._tasks.pop)

    async def _submit(self, rid, protocol, batch, body):
        loop = asyncio.get_running_loop()
        deadline = min(row.deadline for row in batch)
        url = None
        try:
            if self._router is not None:
                started = loop.time()
                engine = await self._router.reserve(
                    rid,
                    self._policy_id,
                    protocol,
                    len(batch),
                    len(body),
                    deadline - started,
                )
                self._reserve_time += loop.time() - started
                url = self._targets[engine].url
            return await self._http.submit(
                STEP_PATH,
                body,
                content_type=wire.CONTENT_TYPE,
                branches=len(batch),
                protocol=protocol,
                request_id=rid,
                url=url,
                reserved=self._router is not None,
                headers={"X-Rehearsal-Timeout": str(deadline - loop.time())},
            )
        except (Exception, asyncio.CancelledError):
            if self._router is not None:
                # A late cancel cannot release capacity already claimed by the WM.
                await self._router.cancel(rid)
            raise

    async def _exchange(self, protocol, batch):
        rid = uuid.uuid4().hex
        # The policy sampling seed identifies the rollout. The model still uses
        # its configured seed plus the chunk index from the context.
        ids = [
            f"{rid}/{i}/{row.branch_id}/{row.context.metadata.get(ROLLOUT_CHUNK_INDEX, 0)}/{row.seed}"
            for i, row in enumerate(batch)
        ]
        start = time.monotonic()
        parts = await asyncio.to_thread(
            wire.prepare,
            [
                (uid, vars(row.context), row.actions)
                for uid, row in zip(ids, batch, strict=True)
            ],
        )
        self._metrics["encode_time"] += time.monotonic() - start
        size = sum(map(len, parts))
        if size > self._max_bytes:
            if len(batch) == 1:
                raise ValueError("WM branch exceeds max_bytes.")
            mid = len(batch) // 2
            return await self._exchange(protocol, batch[:mid]) + await self._exchange(
                protocol, batch[mid:]
            )
        async with self._available:
            await self._available.wait_for(
                lambda: self._bytes + size <= self._max_bytes
            )
            self._bytes += size
        try:
            start = time.monotonic()
            body = await asyncio.to_thread(b"".join, parts)
            self._metrics["encode_time"] += time.monotonic() - start
            if all(row.future.cancelled() for row in batch):
                return [None] * len(batch)
            request = asyncio.create_task(self._submit(rid, protocol, batch, body))

            def cancel_empty(future):
                if (
                    future.cancelled()
                    and not request.cancelling()
                    and all(row.future.cancelled() for row in batch)
                ):
                    request.cancel()

            for row in batch:
                row.future.add_done_callback(cancel_empty)
            try:
                reply = await request
            except asyncio.CancelledError:
                # A cancelled byte-split child must not cancel its siblings.
                if asyncio.current_task().cancelling():
                    raise
                return [None] * len(batch)
            finally:
                for row in batch:
                    row.future.remove_done_callback(cancel_empty)
        finally:
            async with self._available:
                self._bytes -= size
                self._available.notify_all()
        start = time.monotonic()
        results = await asyncio.to_thread(unpack_steps, reply, ids)
        self._metrics["decode_time"] += time.monotonic() - start
        return results

    async def _send(self, protocol, batch):
        try:
            try:
                async with asyncio.timeout_at(min(row.deadline for row in batch)):
                    results = await self._exchange(protocol, batch)
            except Exception as exc:
                results = [exc] * len(batch)
            for row, result in zip(batch, results, strict=True):
                if not row.future.done():
                    if isinstance(result, Exception):
                        self._metrics["branch_errors"] += 1
                        row.future.set_exception(result)
                    else:
                        row.future.set_result(result)
        finally:
            for row in batch:
                if not row.future.done():
                    row.future.cancel()
                self._slots.release()

    async def close(self):
        self._closed = True
        if self._http is not None:
            self._flush()
            # Leave the send tasks alive to complete any outstanding cancel RPCs.
            for batch in self._tasks.values():
                for row in batch:
                    row.future.cancel()
            await asyncio.gather(*self._tasks, return_exceptions=True)
            await self._http.close()
            if self._router is not None:
                await self._router.close()

    def take_metrics(self) -> dict[str, float]:
        if self._http is None:
            return {}
        metrics = {**self._http.take_metrics(), **self._metrics}
        self._metrics.clear()
        if self._latencies:
            samples = sorted(self._latencies)
            for p in (50, 95, 99):
                metrics[f"branch_p{p}_time"] = samples[
                    math.ceil(len(samples) * p / 100) - 1
                ]
            self._latencies.clear()
        result = {
            f"perf/rollout/wm_http/{key}": float(val) for key, val in metrics.items()
        }
        if self._router is not None:
            result["perf/rollout/wm_router/reserve_time"] = self._reserve_time
            self._reserve_time = 0.0
        return result


@dataclass
class WorldModelItem:
    """One branch's request: its context and the policy's chunk ``[P, A]``."""

    context: WorldModelContext
    policy_actions: torch.Tensor


def split_world_model_output(
    output: Any, *, rows: int, width: int
) -> list[WorldModelStep]:
    """One :class:`WorldModelStep` per branch of a ``rollout`` output."""

    def per_branch(value: torch.Tensor | None, dtype: torch.dtype, name: str):
        if value is None:
            return [None] * rows
        tensor = step_tensor(value, width=width, dtype=dtype, name=name)
        return [tensor[index].clone() for index in range(rows)]

    rewards = per_branch(output.rewards, torch.float32, "rewards")
    terminations = per_branch(output.terminations, torch.bool, "terminations")
    truncations = per_branch(output.truncations, torch.bool, "truncations")
    return [
        WorldModelStep(
            observations=[
                index_nested(observation, index) for observation in output.observations
            ],
            next_context=output.next_contexts[index],
            rewards=rewards[index],
            terminations=terminations[index],
            truncations=truncations[index],
        )
        for index in range(rows)
    ]


class LocalWorldModelService(BatchedService[WorldModelItem, WorldModelStep]):
    """A world model in this process, stepping batches of branches.

    Args:
        model: The frozen world model.
        convert: The embodiment's map from policy actions into the model's
            action space (``Embodiment.action_converter``); ``None`` keeps
            the policy's.
        max_batch: Largest batch of branches per ``rollout`` call.
        max_delay_s: Longest a branch waits for its batch to fill.
        max_concurrency: ``rollout`` calls that may run at once. The Saros and
            Cosmos SGLang engines accept concurrent calls and group their
            requests themselves.
        device: The model's device; policy actions are moved there.
    """

    def __init__(
        self,
        model: BaseWorldModel,
        *,
        convert: Callable[[Any], torch.Tensor] | None = None,
        max_batch: int,
        max_delay_s: float,
        max_concurrency: int = 1,
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__(
            name="world_model",
            max_batch=max_batch,
            max_delay_s=max_delay_s,
            max_concurrency=max_concurrency,
            device=device,
        )
        self.model = model
        self.convert = convert
        self.device = None if device is None else torch.device(device)

    async def step(
        self,
        context: WorldModelContext,
        policy_actions: torch.Tensor,
        *,
        branch_id: str = "",
        seed: int = 0,
    ) -> WorldModelStep:
        """Imagine one branch's chunk of ``[P, A]`` policy actions."""
        return await self._submit(WorldModelItem(context, policy_actions))

    def _batch_key(self, item: WorldModelItem) -> Any:
        return item.context.metadata[EMBODIMENT]

    def _run_batch_blocking(self, items: list[WorldModelItem]) -> list[WorldModelStep]:
        actions = torch.stack([item.policy_actions for item in items])
        if self.device is not None:
            actions = actions.to(self.device)
        request = WorldModelRolloutRequest.from_policy_actions(
            [item.context for item in items], actions, self.convert
        )
        output = self.model.rollout(request)
        self._add_timing(output.metadata.get("timing", {}))
        self._add_timing(output.metadata.get("stats", {}))
        return split_world_model_output(
            output, rows=len(items), width=int(actions.shape[1])
        )
