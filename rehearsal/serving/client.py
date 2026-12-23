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

"""Async transport and per-process routing for model inference.

Each client belongs to a single event loop. Encoders and model-specific request
IDs stay with the backend. One HTTP exchange can contain several branches.
"""

from __future__ import annotations

import asyncio
import math
import random
import time
import uuid
from collections import Counter, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import aiohttp


class InferenceError(RuntimeError):
    """The request failed or the server returned an invalid response."""


def _positive(value: int) -> bool:
    return type(value) is int and value > 0


@dataclass(frozen=True)
class Endpoint:
    """One engine. Capacity and reported load count branches across all replicas."""

    url: str
    node: str = ""
    replicas: int = 1
    micro_batch: int = 1
    capacity: int | None = None
    protocols: tuple[str, ...] = ()
    token: str = field(default="", repr=False)

    def authorization(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.token}"} if self.token else {}

    def __post_init__(self):
        url = urlsplit(self.url)
        if (
            url.scheme not in ("http", "https")
            or not url.hostname
            or url.query
            or url.fragment
            or url.username is not None
        ):
            raise ValueError("An endpoint must be an HTTP(S) base URL.")
        if not (_positive(self.replicas) and _positive(self.micro_batch)) or (
            self.capacity is not None and not _positive(self.capacity)
        ):
            raise ValueError(
                "Endpoint replicas, micro_batch and capacity must be positive integers."
            )
        object.__setattr__(self, "url", self.url.rstrip("/"))


@dataclass
class _Route:
    endpoint: Endpoint
    local: int = 0
    other: int = 0
    expires: float = 0
    healthy: bool = True
    health_path: str = "/health"
    probe_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def load(self, now: float) -> int:
        return self.local + (self.other if now < self.expires else 0)

    def matches(self, protocol: str | None, count: int) -> bool:
        ep = self.endpoint
        return (not ep.protocols or protocol in ep.protocols) and (
            ep.capacity is None or count <= ep.capacity
        )


class InferenceClient:
    """A shared HTTP pool with backpressure on branches and encoded request bytes.

    The deadline includes waiting to be admitted. Calls do not replay failed POSTs.
    A pinned URL selects a single engine, including when it is on another node.
    """

    def __init__(
        self,
        endpoints: Sequence[Endpoint],
        *,
        node: str = "",
        timeout: float = 60.0,
        max_in_flight: int = 16,
        max_bytes: int = 256 << 20,
        policy: str = "least_in_flight",
        max_response_bytes: int = 512 << 20,
        load_ttl: float = 1.0,
    ):
        self._routes = {ep.url: _Route(ep) for ep in endpoints}
        if not endpoints or len(self._routes) != len(endpoints):
            raise ValueError("Expected one or more distinct inference endpoints.")
        if not all(map(_positive, (max_in_flight, max_bytes, max_response_bytes))):
            raise ValueError("HTTP branch and byte budgets must be positive integers.")
        if not all(0 < t < math.inf for t in (timeout, load_ttl)):
            raise ValueError("HTTP timeout and load_ttl must be finite and positive.")
        if policy not in {"least_in_flight", "power_of_two", "round_robin"}:
            raise ValueError(f"Unsupported routing policy {policy!r}.")
        self._node, self._policy, self._timeout = node, policy, timeout
        self._limit, self._max_bytes, self._max_response = (
            max_in_flight,
            max_bytes,
            max_response_bytes,
        )
        self._load_ttl = load_ttl
        # Routing decisions must not consume the rollout sampler's RNG stream.
        self._rng = random.Random()
        self._cursor = self._branches = self._bytes = 0
        self._changed = asyncio.Event()
        self._requests: set[str] = set()
        self._session: aiohttp.ClientSession | None = None
        self._closed = False
        self._metrics = Counter()
        self._latencies: deque[float] = deque(maxlen=8192)

    def _pool(self) -> aiohttp.ClientSession:
        if self._closed:
            raise InferenceError("Inference client is closed.")
        if self._session is None:
            self._session = aiohttp.ClientSession(
                connector=aiohttp.TCPConnector(limit=self._limit),
                timeout=aiohttp.ClientTimeout(total=None),
                cookie_jar=aiohttp.DummyCookieJar(),
                trust_env=False,
            )
        return self._session

    def _targets(self, url: str | None) -> list[_Route]:
        if url is None:
            return list(self._routes.values())
        try:
            return [self._routes[url.rstrip("/")]]
        except KeyError as exc:
            raise ValueError("Unknown inference endpoint.") from exc

    def report_load(self, url: str, branches: int, *, healthy: bool = True) -> None:
        """Record outstanding server work, discounting live reservations on this client."""
        if type(branches) is not int or branches < 0:
            raise ValueError("Reported load must be a nonnegative branch count.")
        (route,) = self._targets(url)
        route.healthy = healthy
        route.other = max(0, branches - route.local)
        route.expires = time.monotonic() + self._load_ttl
        self._changed.set()

    def _feedback(
        self, route: _Route, response: aiohttp.ClientResponse, completed: int
    ) -> None:
        value = response.headers.get("X-Rehearsal-In-Flight")
        if value is None:
            return
        try:
            outstanding = int(value)
            if outstanding < 0:
                raise ValueError("Negative load.")
        except ValueError as error:
            raise InferenceError("Invalid server branch count.") from error
        # Completed branches still count against our local reservations until
        # the response has been read and returned to the caller.
        self.report_load(route.endpoint.url, outstanding + completed)

    def _pick(self, candidates: list[_Route], now: float) -> _Route:
        local = [r for r in candidates if self._node and r.endpoint.node == self._node]
        # Prefer a free local micro-batch. Once every local engine has a full
        # wave of work, compare the backlog with other eligible nodes.
        choices = (
            local
            if any(
                r.load(now) < r.endpoint.replicas * r.endpoint.micro_batch
                for r in local
            )
            else candidates
        )
        if self._policy == "round_robin":
            route = choices[self._cursor % len(choices)]
            self._cursor += 1
            return route
        if self._policy == "power_of_two" and len(choices) > 2:
            choices = self._rng.sample(choices, 2)
        return min(
            choices,
            key=lambda r: (
                r.load(now) / (r.endpoint.replicas * r.endpoint.micro_batch),
                bool(self._node and r.endpoint.node != self._node),
                self._rng.random(),
            ),
        )

    async def _acquire(
        self, routes: list[_Route], count: int, size: int, *, control: bool
    ) -> _Route:
        # No await between checking and reserving both budgets on this event loop.
        while not self._closed:
            now = time.monotonic()
            stale = [
                r for r in routes if not control and not r.healthy and r.expires <= now
            ]
            if stale:
                await asyncio.gather(
                    *(self._probe(r, min(1.0, self._timeout)) for r in stale)
                )
                continue
            live = [r for r in routes if control or r.healthy]
            if not live:
                raise InferenceError("No healthy inference endpoint.")
            if (
                self._branches + count <= self._limit
                and self._bytes + size <= self._max_bytes
            ):
                choices = [
                    r
                    for r in live
                    if r.endpoint.capacity is None
                    or r.load(now) + count <= r.endpoint.capacity
                ]
                if choices:
                    route = self._pick(choices, now)
                    self._branches += count
                    self._bytes += size
                    route.local += count
                    return route
            # A full server's last report can expire without any local completion.
            delay = min(
                (r.expires - now for r in routes if r.expires > now), default=None
            )
            self._changed.clear()
            try:
                async with asyncio.timeout(delay):
                    await self._changed.wait()
            except TimeoutError:
                pass
        raise InferenceError("Inference client is closed.")

    async def _read(self, response: aiohttp.ClientResponse, request_id: str) -> bytes:
        if not 200 <= response.status < 300:
            raise InferenceError(
                f"Inference request {request_id} answered {response.status}."
            )
        if response.headers.get("X-Request-ID", request_id) != request_id:
            raise InferenceError("Mismatched inference response ID.")
        if (response.content_length or 0) > self._max_response:
            raise InferenceError("Inference response exceeds max_response_bytes.")
        # aiohttp enforces Content-Length. Avoid a second full-size copy of a
        # large WM reply when the wire length is also the decoded length.
        if response.content_length is not None and not response.headers.get(
            "Content-Encoding"
        ):
            return await response.read()
        data = bytearray()
        async for chunk in response.content.iter_chunked(65536):
            if len(data) + len(chunk) > self._max_response:
                raise InferenceError("Inference response exceeds max_response_bytes.")
            data.extend(chunk)
        return bytes(data)

    async def _post(self, route, path, body, fields, rid, branches, *, track_load):
        endpoint = route.endpoint
        metrics = self._metrics
        metrics["requests"] += 1
        metrics["branches"] += branches
        metrics["sent_bytes"] += len(body)
        remote = self._node and endpoint.node and endpoint.node != self._node
        if remote:
            metrics["cross_node_bytes"] += len(body)
        async with self._pool().post(
            endpoint.url + path,
            data=body,
            headers={
                **fields,
                **endpoint.authorization(),
                "X-Request-ID": rid,
                "X-Rehearsal-Branches": str(branches),
            },
            allow_redirects=False,
        ) as response:
            if track_load and response.status == 503:
                self.report_load(endpoint.url, 0, healthy=False)
            data = await self._read(response, rid)
            if track_load:
                self._feedback(route, response, branches)
            metrics["received_bytes"] += len(data)
            if remote:
                metrics["cross_node_bytes"] += len(data)
            return data

    async def submit(
        self,
        path: str,
        body: bytes,
        *,
        content_type: str,
        branches: int = 1,
        url: str | None = None,
        protocol: str | None = None,
        request_id: str | None = None,
        timeout: float | None = None,
        headers: Mapping[str, str] | None = None,
        control: bool = False,
        reserved: bool = False,
    ) -> bytes:
        """Send one already-encoded body. The caller owns encoding and parsing.

        A host can explicitly wake a sleeping server even while inference
        health probes are failing. Control requests always target one URL.
        For reserved requests the caller owns local budgets and has already
        obtained capacity at the specified URL from the shared WM router.
        """
        if control and url is None:
            raise ValueError("Control requests must specify a URL.")
        if reserved and url is None:
            raise ValueError("Reserved requests must specify a URL.")
        timeout = self._timeout if timeout is None else timeout
        if not 0 < timeout < math.inf or not path.startswith("/"):
            raise ValueError(
                "Expected a positive finite timeout and a path starting with '/'."
            )
        if (
            not _positive(branches)
            or branches > self._limit
            or len(body) > self._max_bytes
        ):
            raise ValueError("Request exceeds the branch or byte budget.")
        targets = [r for r in self._targets(url) if r.matches(protocol, branches)]
        if not targets:
            raise ValueError("No endpoint supports this protocol and branch count.")
        rid = request_id or uuid.uuid4().hex
        if rid in self._requests:
            raise ValueError("Duplicate in-flight inference request ID.")
        self._requests.add(rid)
        start = time.monotonic()
        route = None
        metrics = self._metrics
        try:
            async with asyncio.timeout(timeout):
                if reserved:
                    (route,) = targets
                else:
                    route = await self._acquire(
                        targets, branches, len(body), control=control
                    )
                sent = time.monotonic()
                return await self._post(
                    route,
                    path,
                    body,
                    {**(headers or {}), "Content-Type": content_type},
                    rid,
                    branches,
                    track_load=not reserved,
                )
        except asyncio.CancelledError:
            metrics["cancelled"] += 1
            raise
        except TimeoutError:
            metrics["timeouts"] += 1
            raise
        except (aiohttp.ClientError, InferenceError) as exc:
            metrics["errors"] += 1
            if isinstance(exc, InferenceError):
                raise
            if (
                not reserved
                and route is not None
                and isinstance(exc, aiohttp.ClientConnectionError)
            ):
                self.report_load(route.endpoint.url, 0, healthy=False)
            raise InferenceError(f"Inference request {rid} failed: {exc}") from exc
        finally:
            end = time.monotonic()
            self._requests.remove(rid)
            if route is not None:
                metrics["http_time"] += end - sent
                if not reserved:
                    self._branches -= branches
                    self._bytes -= len(body)
                    route.local -= branches
                    self._changed.set()
            metrics["queue_wait_time"] += (end if route is None else sent) - start
            metrics["request_time"] += end - start
            self._latencies.append(end - start)

    async def submit_batch(
        self, path: str, bodies: Sequence[bytes], *, content_type: str, **kwargs
    ) -> list[bytes]:
        """Submit independent requests, preserving order and draining siblings on failure."""
        tasks = [
            asyncio.create_task(
                self.submit(path, body, content_type=content_type, **kwargs)
            )
            for body in bodies
        ]
        try:
            return await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _probe(
        self, route: _Route, timeout: float, path: str | None = None
    ) -> bool:
        # Re-check once per failed endpoint and TTL, even if several submitters
        # notice expiry concurrently. An explicit health() always refreshes.
        async with route.probe_lock:
            if path is not None:
                route.health_path = path
            elif route.healthy or route.expires > time.monotonic():
                return route.healthy
            pool = self._pool()
            try:
                async with asyncio.timeout(timeout):
                    async with pool.get(
                        route.endpoint.url + route.health_path,
                        headers=route.endpoint.authorization(),
                        allow_redirects=False,
                    ) as response:
                        route.healthy = 200 <= response.status < 300
                        if route.healthy:
                            self._feedback(route, response, 0)
            except (TimeoutError, aiohttp.ClientError, InferenceError):
                route.healthy = False
            if not route.healthy:
                self.report_load(route.endpoint.url, 0, healthy=False)
            self._changed.set()
            return route.healthy

    async def health(
        self,
        path: str = "/health",
        *,
        url: str | None = None,
        timeout: float | None = None,
    ) -> bool:
        """Refresh health and load of all selected endpoints, even before TTL expiry."""
        timeout = self._timeout if timeout is None else timeout
        if not path.startswith("/") or not 0 < timeout < math.inf:
            raise ValueError(
                "Health requires an absolute path and a finite positive timeout."
            )
        return all(
            await asyncio.gather(
                *(self._probe(r, timeout, path) for r in self._targets(url))
            )
        )

    async def close(self) -> None:
        self._closed = True
        self._changed.set()
        if self._session is not None:
            await self._session.close()

    def take_metrics(self) -> dict[str, float]:
        """Consume interval counters and percentiles of the last 8192 requests."""
        values = dict(self._metrics)
        self._metrics.clear()
        if self._latencies:
            samples = sorted(self._latencies)
            for p in (50, 95, 99):
                values[f"p{p}_time"] = samples[math.ceil(len(samples) * p / 100) - 1]
            self._latencies.clear()
        return values
