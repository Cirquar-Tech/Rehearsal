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

"""Run a private aiohttp service while its Ray worker or driver is blocked."""

from __future__ import annotations

import asyncio
import secrets
import socket
import threading

from aiohttp import web

from rehearsal.serving.client import Endpoint


def node_id() -> str:
    """Ray allocations on a shared IP can have different device sets."""
    import ray

    return ray.get_runtime_context().get_node_id() if ray.is_initialized() else "local"


class HttpHost:
    """Own the socket, event loop and thread of a rollout HTTP service."""

    def __init__(self, app: web.Application, *, name: str, **metadata):
        import ray

        host = ray.util.get_node_ip_address() if ray.is_initialized() else "127.0.0.1"
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._loop.run_forever, name=name, daemon=True
        )
        self._thread.start()
        try:
            with socket.create_server((host, 0)) as sock:
                self.endpoint = Endpoint(
                    f"http://{host}:{sock.getsockname()[1]}",
                    node=node_id(),
                    token=secrets.token_urlsafe(32),
                    **metadata,
                )
                self.call(self._start(app, sock.dup()))
        except BaseException:
            self.close()
            raise

    async def _start(self, app, sock):
        self._runner = web.AppRunner(app, access_log=None, auto_decompress=False)
        try:
            await self._runner.setup()
            await web.SockSite(self._runner, sock).start()
        except BaseException:
            sock.close()
            raise

    def authorize(self, request):
        if not secrets.compare_digest(
            request.headers.get("Authorization", "").encode(),
            f"Bearer {self.endpoint.token}".encode(),
        ):
            raise web.HTTPUnauthorized()

    def call(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result()

    @property
    def closed(self):
        return self._loop.is_closed()

    def close(self):
        if self.closed:
            return
        try:
            if hasattr(self, "_runner"):
                self.call(self._runner.cleanup())
            self.call(self._loop.shutdown_default_executor())
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join()
            self._loop.close()
