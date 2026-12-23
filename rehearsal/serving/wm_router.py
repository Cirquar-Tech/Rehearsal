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

"""Small control messages for the shared WM pool. Payloads go directly to the WM."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass

import aiohttp
from aiohttp import web

from rehearsal.serving.client import Endpoint, InferenceError
from rehearsal.serving.http_host import HttpHost
from rehearsal.serving.wm_scheduler import WMScheduler

_PREFIX = "/v1/wm-router/"


@dataclass(frozen=True)
class PolicyRoute:
    """Global engine IDs in the same order as the policy's endpoint list."""

    router: Endpoint
    policy_id: int
    engines: tuple[int, ...]


class WMRouterServer:
    """One driver-owned scheduler, including engines shared across nodes."""

    def __init__(self, *, max_bytes: int, policy: str, timeout: float):
        self._max_bytes = max_bytes
        self._policy = policy
        self._timeout = timeout
        self._scheduler: WMScheduler | None = None
        app = web.Application()
        app.router.add_post(_PREFIX + "{op:reserve|claim|cancel|finish}", self._handle)
        self._host = HttpHost(app, name="wm-router")
        self.endpoint = self._host.endpoint

    def configure(
        self,
        endpoints: Sequence[Endpoint],
        routes: Sequence[Sequence[int]],
        policy_nodes: Sequence[str],
    ):
        """Register the engine inventory before handing routes to policy workers."""
        self._scheduler = WMScheduler(
            endpoints,
            routes,
            policy_nodes,
            max_bytes=self._max_bytes,
            policy=self._policy,
        )

    async def _handle(self, request: web.Request) -> web.Response:
        self._host.authorize(request)
        scheduler = self._scheduler
        if scheduler is None:
            raise web.HTTPServiceUnavailable()
        op = request.match_info["op"]
        try:
            fields = await request.json()
            if op == "reserve":
                engine = await scheduler.reserve(**fields)
                return web.json_response({"engine_id": engine})
            if op == "claim":
                scheduler.claim(**fields)
            elif op == "finish":
                scheduler.finish(**fields)
            else:
                scheduler.cancel(**fields)
            return web.Response(status=204)
        except TimeoutError as exc:
            raise web.HTTPRequestTimeout() from exc
        except InferenceError as exc:
            raise web.HTTPConflict(text=str(exc)) from exc
        except (KeyError, TypeError, ValueError) as exc:
            raise web.HTTPBadRequest() from exc

    async def _on_loop(self, method):
        return method()

    def open(self):
        self._host.call(self._on_loop(self._scheduler.open))

    def drain(self):
        self._host.call(asyncio.wait_for(self._scheduler.drain(), self._timeout))

    def abort(self):
        if self._scheduler is not None and not self._host.closed:
            self._host.call(self._on_loop(self._scheduler.abort))

    def take_metrics(self) -> dict[str, float]:
        return self._host.call(self._on_loop(self._scheduler.take_metrics))

    def close(self):
        try:
            self.abort()
        finally:
            self._host.close()


class RouterClient:
    """Control connections belong to the calling policy or WM event loop."""

    def __init__(self, endpoint: Endpoint, *, timeout: float):
        self._endpoint = endpoint
        self._timeout = timeout
        self._sessions: dict[bool, aiohttp.ClientSession] = {}

    async def _post(self, op: str, **fields):
        # Long-polling reserves must leave a connection available for cancellation.
        waiting = op == "reserve"
        if waiting not in self._sessions:
            self._sessions[waiting] = aiohttp.ClientSession(
                headers=self._endpoint.authorization(),
                cookie_jar=aiohttp.DummyCookieJar(),
                trust_env=False,
            )
        timeout = fields.get("remaining_s", self._timeout)
        try:
            async with asyncio.timeout(timeout):
                async with self._sessions[waiting].post(
                    self._endpoint.url + _PREFIX + op,
                    json=fields,
                    allow_redirects=False,
                    timeout=aiohttp.ClientTimeout(total=None),
                ) as response:
                    if response.status == 408:
                        raise TimeoutError("WM reservation expired or revoked.")
                    if response.status >= 300:
                        raise InferenceError(
                            f"WM router {op} failed: {response.status} {await response.text()}"
                        )
                    if waiting:
                        return (await response.json())["engine_id"]
        except aiohttp.ClientError as exc:
            raise InferenceError(f"WM router {op} failed: {exc}") from exc

    async def reserve(
        self,
        rid: str,
        policy_id: int,
        protocol: str,
        branches: int,
        body_bytes: int,
        remaining_s: float,
    ) -> int:
        return await self._post(
            "reserve",
            rid=rid,
            policy_id=policy_id,
            protocol=protocol,
            branches=branches,
            body_bytes=body_bytes,
            remaining_s=remaining_s,
        )

    async def claim(self, rid: str, engine_id: int):
        await self._post("claim", rid=rid, engine_id=engine_id)

    async def finish(self, rid: str, engine_id: int):
        await self._post("finish", rid=rid, engine_id=engine_id)

    async def cancel(self, rid: str):
        await self._post("cancel", rid=rid)

    async def close(self):
        for session in self._sessions.values():
            await session.close()
        self._sessions.clear()
