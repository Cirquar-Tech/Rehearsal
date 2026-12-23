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

"""The WM worker's binary HTTP boundary. Model execution stays in its service."""

from __future__ import annotations

import asyncio
import logging
import math
from collections import Counter
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any

import torch
from aiohttp import web

from rehearsal.core.world_model_io import EMBODIMENT, WorldModelContext, index_nested
from rehearsal.serving import wire
from rehearsal.serving.client import Endpoint, InferenceError
from rehearsal.serving.http_host import HttpHost
from rehearsal.serving.wm_router import RouterClient

if TYPE_CHECKING:
    from rehearsal.services.world_model import WorldModelStep

STEP_PATH = "/v1/world_model/step"
logger = logging.getLogger(__name__)


def _same_frame(history: Any, frame: Any) -> bool:
    """Check the unbatched history against a one-row observation."""
    if isinstance(frame, torch.Tensor):
        return (
            isinstance(history, torch.Tensor)
            and history.dtype == frame.dtype
            and frame.ndim > 0
            and len(frame) == 1
            and torch.equal(history, frame[0])
        )
    if isinstance(frame, dict):
        return (
            isinstance(history, dict)
            and history.keys() == frame.keys()
            and all(_same_frame(history[k], value) for k, value in frame.items())
        )
    if isinstance(frame, list) and len(frame) == 1:
        frame = frame[0]
    return (
        isinstance(frame, (str, int, float, type(None)))
        and type(history) is type(frame)
        and history == frame
    )


def pack_step(step: WorldModelStep) -> dict:
    # A plugin can maintain extra observations. Only elide a verified suffix.
    context = vars(step.next_context).copy()
    history = step.next_context.condition_observations
    count = len(history)
    if 0 < count <= len(step.observations) and all(
        _same_frame(h, f)
        for h, f in zip(history, step.observations[-count:], strict=True)
    ):
        context["condition_observations"] = count
    # Replacing metadata also propagates deleted keys, e.g. GigaWorld's first frame.
    return {**vars(step), "next_context": context}


def unpack_steps(body: bytes, ids: list[str]) -> list[WorldModelStep | Exception]:
    from rehearsal.services.world_model import WorldModelStep

    entries = wire.decode(body)
    if not isinstance(entries, list) or len(entries) != len(ids):
        raise InferenceError("Invalid WM reply count.")
    results = {}
    for uid, data in entries:
        if uid in results or uid not in ids:
            raise InferenceError("Unexpected or duplicate WM branch ID.")
        if "error" in data:
            results[uid] = InferenceError(f"WM branch {uid} failed ({data['error']}).")
            continue
        context = data.pop("next_context")
        count = context["condition_observations"]
        if isinstance(count, int):
            if not 0 < count <= len(data["observations"]):
                raise InferenceError("Invalid WM history length.")
            context["condition_observations"] = [
                index_nested(frame, 0, keepdim=False)
                for frame in data["observations"][-count:]
            ]
        results[uid] = WorldModelStep(**data, next_context=WorldModelContext(**context))
    return [results[uid] for uid in ids]


def _decode_requests(body, rid, count, protocols):
    records = wire.decode(body)
    if not isinstance(records, list) or len(records) != count:
        raise ValueError("Invalid WM request count.")
    requests = []
    for i, (uid, payload, actions) in enumerate(records):
        context = WorldModelContext(**payload)
        if not isinstance(context.metadata, dict):
            raise ValueError("Invalid WM metadata.")
        if (
            not isinstance(uid, str)
            or not uid.startswith(f"{rid}/{i}/")
            or not isinstance(actions, torch.Tensor)
            or actions.ndim != 2
            or context.metadata[EMBODIMENT] not in protocols
        ):
            raise ValueError("Invalid WM request.")
        requests.append((uid, context, actions))
    return requests


class WorldModelServer:
    """Serve one logical engine on its own loop, draining work before offload."""

    def __init__(
        self,
        step: Callable[..., Awaitable[WorldModelStep]],
        *,
        replicas: int,
        micro_batch: int,
        capacity: int,
        protocols: tuple[str, ...],
        max_bytes: int,
        max_response_bytes: int,
        timeout: float,
        router: Endpoint | None = None,
        engine_id: int = 0,
    ):
        self._step = step
        self._timeout = timeout
        self._max_bytes, self._max_response_bytes = max_bytes, max_response_bytes
        self._active = self._bytes = 0
        self._ready = False
        self._admission = asyncio.Condition()
        self._metrics = Counter()
        self._engine_id = engine_id
        self._router = RouterClient(router, timeout=timeout) if router else None
        app = web.Application(client_max_size=self._max_bytes + 1)
        app.router.add_get("/health", self._health)
        app.router.add_post(STEP_PATH, self._handle)
        app.on_cleanup.append(self._cleanup)
        self._host = HttpHost(
            app,
            name="wm-http",
            replicas=replicas,
            micro_batch=micro_batch,
            capacity=capacity,
            protocols=protocols,
        )
        self.endpoint = self._host.endpoint

    async def _cleanup(self, app):
        if self._router is not None:
            await self._router.close()

    def _check(self, request):
        self._host.authorize(request)
        if not self._ready:
            raise web.HTTPServiceUnavailable()

    async def _health(self, request):
        self._check(request)
        return web.Response(headers={"X-Rehearsal-In-Flight": str(self._active)})

    async def _handle(self, request):
        self._check(request)
        rid = request.headers.get("X-Request-ID", "")
        size = request.content_length
        try:
            count = int(request.headers.get("X-Rehearsal-Branches", "0"))
            remaining = float(request.headers.get("X-Rehearsal-Timeout", "0"))
        except ValueError:
            raise web.HTTPBadRequest() from None
        if (
            request.content_type != wire.CONTENT_TYPE
            or request.headers.get("Content-Encoding")
            or not rid
            or not math.isfinite(remaining)
            or remaining <= 0
            or size is None
            or not 0 < size <= self._max_bytes
            or not 0 < count <= self.endpoint.capacity
        ):
            raise web.HTTPBadRequest()
        loop = asyncio.get_running_loop()
        started = loop.time()
        deadline = started + min(remaining, self._timeout)
        async with self._admission:
            async with asyncio.timeout_at(deadline):
                await self._admission.wait_for(
                    lambda: (
                        not self._ready
                        or (
                            self._active + count <= self.endpoint.capacity
                            and self._bytes + size <= self._max_bytes
                        )
                    )
                )
            self._check(request)
            self._active += count
            self._bytes += size
        self._metrics["admission_time"] += loop.time() - started
        claimed = False
        try:
            async with asyncio.timeout_at(deadline):
                body = await request.read()
            try:
                rows = await asyncio.to_thread(
                    _decode_requests, body, rid, count, self.endpoint.protocols
                )
            except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
                raise web.HTTPBadRequest() from None
            if loop.time() >= deadline:
                raise web.HTTPRequestTimeout()
            if self._router is not None:
                started = loop.time()
                await self._router.claim(rid, self._engine_id)
                claimed = True
                self._metrics["claim_time"] += loop.time() - started
                if loop.time() >= deadline:
                    raise web.HTTPRequestTimeout()
            # A caller timing out cannot cancel model work underneath an offload.
            steps = await asyncio.gather(
                *(self._step(ctx, actions) for _, ctx, actions in rows),
                return_exceptions=True,
            )

            def encode_results():
                replies = []
                for (uid, _, _), result in zip(rows, steps, strict=True):
                    if isinstance(result, BaseException):
                        logger.error("WM branch %s failed", uid, exc_info=result)
                        data = {"error": type(result).__name__}
                    else:
                        data = pack_step(result)
                    replies.append((uid, data))
                parts = wire.prepare(replies)
                if sum(map(len, parts)) > self._max_response_bytes:
                    raise web.HTTPInternalServerError(
                        text="WM response exceeds max_response_bytes."
                    )
                return b"".join(parts)

            payload = await asyncio.to_thread(encode_results)
            return web.Response(
                body=payload,
                content_type=wire.CONTENT_TYPE,
                headers={
                    "X-Request-ID": rid,
                    "X-Rehearsal-In-Flight": str(self._active - count),
                },
            )
        finally:
            async with self._admission:
                self._active -= count
                self._bytes -= size
                self._admission.notify_all()
            if claimed:
                started = loop.time()
                await self._router.finish(rid, self._engine_id)
                self._metrics["finish_time"] += loop.time() - started

    async def _set_ready(self, ready):
        async with self._admission:
            self._ready = ready
            self._admission.notify_all()
            if not ready:
                await self._admission.wait_for(lambda: self._active == 0)

    def set_ready(self, ready: bool):
        self._host.call(self._set_ready(ready))

    def take_metrics(self) -> dict[str, float]:
        async def collect():
            values, self._metrics = self._metrics, Counter()
            return {
                f"perf/rollout/wm_router/{key}": value for key, value in values.items()
            }

        return self._host.call(collect())

    def close(self):
        if self._host.closed:
            return
        try:
            self.set_ready(False)
        finally:
            self._host.close()
