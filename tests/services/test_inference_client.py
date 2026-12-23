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

"""The shared WM/RM HTTP path against real loopback servers."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from aiohttp import web

from rehearsal.serving.client import Endpoint, InferenceClient, InferenceError


@asynccontextmanager
async def _server(handler):
    app = web.Application()
    app.router.add_route("*", "/{path:.*}", handler)
    runner = web.AppRunner(app, shutdown_timeout=0.1)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        yield f"http://127.0.0.1:{runner.addresses[0][1]}"
    finally:
        await runner.cleanup()


@asynccontextmanager
async def _client(*endpoints, **kwargs):
    client = InferenceClient(endpoints, **kwargs)
    try:
        yield client
    finally:
        await client.close()


def _post(client, data=b"x", **kwargs):
    return client.submit(
        "/generate", data, content_type="application/octet-stream", **kwargs
    )


def test_endpoint_and_budget_validation():
    for bad in (
        "unix:///your/path/pipe",
        "http://",
        "https://user@host",
        "http://a?b=c",
    ):
        with pytest.raises(ValueError):
            Endpoint(bad)
    a = Endpoint("http://a")
    for endpoints, kwargs in (
        ([], {}),
        ([a, Endpoint("http://a/")], {}),
        ([a], {"max_bytes": 0}),
        ([a], {"max_in_flight": -1}),
        ([a], {"policy": "random"}),
        ([a], {"timeout": float("nan")}),
    ):
        with pytest.raises(ValueError):
            InferenceClient(endpoints, **kwargs)


def test_binary_and_json_endpoints_keep_identity_and_measure_payloads():
    async def run():
        calls = []

        async def echo(request):
            calls.append(
                (
                    request.path,
                    request.content_type,
                    request.headers["X-Rehearsal-Branches"],
                )
            )
            return web.Response(
                body=await request.read(),
                headers={"X-Request-ID": request.headers["X-Request-ID"]},
            )

        async with (
            _server(echo) as url,
            _client(Endpoint(url, "remote"), node="here") as client,
        ):
            binary = bytes(range(256))
            assert await _post(client, binary, branches=4, request_id="a") == binary
            assert (
                await client.submit("/score", b"{}", content_type="application/json")
                == b"{}"
            )
            assert calls == [
                ("/generate", "application/octet-stream", "4"),
                ("/score", "application/json", "1"),
            ]
            stats = client.take_metrics()
            assert stats["requests"] == 2 and stats["branches"] == 5
            assert stats["sent_bytes"] == stats["received_bytes"] == 258
            assert stats["cross_node_bytes"] == 516
            assert 0 < stats["p50_time"] <= stats["p95_time"] <= stats["p99_time"]
            assert client.take_metrics() == {}

    asyncio.run(run())


@pytest.mark.parametrize("policy", ["least_in_flight", "power_of_two"])
def test_router_respects_capacity_feedback_locality_protocol_and_pin(policy):
    async def run():
        ready = True

        async def first(request):
            if request.path == "/health":
                return web.Response(status=200 if ready else 503)
            return web.Response(body=b"a", headers={"X-Rehearsal-In-Flight": "4"})

        async def second(request):
            return web.Response(body=b"b")

        async with _server(first) as a, _server(second) as b:
            async with _client(
                Endpoint(a, "here", capacity=4, protocols=("p",)),
                Endpoint(b, "else"),
                node="here",
                policy=policy,
            ) as client:
                assert await _post(client) == b"b"
                assert await _post(client, protocol="p") == b"a"
                assert await _post(client, protocol="p") == b"b"
                client.report_load(a, 0)
                assert await _post(client, protocol="p", url=b) == b"b"
                ready = False
                assert not await client.health()
                assert await _post(client, protocol="p") == b"b"
                ready = True
                assert await client.health(url=a)
                assert await _post(client, protocol="p") == b"a"
                with pytest.raises(ValueError):
                    await _post(client, url=a, protocol="q")

            async with _client(
                Endpoint(a), Endpoint(b, replicas=2, micro_batch=2), policy=policy
            ) as client:
                client.report_load(a, 2)
                client.report_load(b, 3)
                assert await _post(client) == b"b"
                client.report_load(b, 10)
                assert await _post(client) == b"a"

    asyncio.run(run())


def test_round_robin_and_expired_server_load():
    async def run():
        async def echo(request):
            return web.Response(text=request.host)

        async with (
            _server(echo) as a,
            _server(echo) as b,
            _client(
                Endpoint(a, capacity=3),
                Endpoint(b),
                policy="round_robin",
                load_ttl=0.02,
            ) as client,
        ):
            assert [await _post(client) for _ in range(3)] == [
                x.removeprefix("http://").encode() for x in (a, b, a)
            ]
            client.report_load(a, 3)
            assert (
                await _post(client, url=a, timeout=1)
                == a.removeprefix("http://").encode()
            )

    asyncio.run(run())


def test_reserved_post_uses_its_assignment_despite_stale_health_and_load():
    async def run():
        calls = []

        async def echo(request):
            calls.append((request.method, request.headers["Authorization"]))
            return web.Response(body=await request.read())

        async with (
            _server(echo) as url,
            _client(Endpoint(url, capacity=1, token="ticket")) as client,
        ):
            client.report_load(url, 1, healthy=False)
            with pytest.raises(ValueError, match="specify a URL"):
                await _post(client, reserved=True)
            assert await _post(client, url=url, reserved=True) == b"x"
            with pytest.raises(InferenceError, match="healthy"):
                await _post(client, url=url)
            assert calls == [("POST", "Bearer ticket")]
            assert client.take_metrics()["requests"] == 1

    asyncio.run(run())


@pytest.mark.parametrize(("count", "size"), [(2, 20), (20, 2)])
def test_credit_wait_timeout_and_cancellation_release_both_budgets(count, size):
    async def run():
        entered = asyncio.Event()
        release = asyncio.Event()
        seen = []

        async def hold(request):
            seen.append(await request.read())
            entered.set()
            await release.wait()
            return web.Response(body=b"ok")

        async with (
            _server(hold) as a,
            _client(Endpoint(a), max_in_flight=count, max_bytes=size) as client,
        ):
            with pytest.raises(ValueError):
                await _post(client, b"x" * (size + 1))
            with pytest.raises(ValueError):
                await _post(client, branches=count + 1)
            task = asyncio.create_task(_post(client, b"ab", branches=2, request_id="a"))
            await asyncio.wait_for(entered.wait(), 2)
            with pytest.raises(ValueError, match="Duplicate"):
                await _post(client, request_id="a")
            with pytest.raises(TimeoutError):
                await _post(client, timeout=0.02)
            assert seen == [b"ab"]
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            release.set()
            assert await _post(client, b"cd", branches=2, timeout=1) == b"ok"
            metrics = client.take_metrics()
            assert metrics["timeouts"] == metrics["cancelled"] == 1
            assert metrics["queue_wait_time"] >= 0.01
            await client.close()
            with pytest.raises(InferenceError, match="closed"):
                await _post(client)

    asyncio.run(run())


def test_failed_batch_drains_siblings_and_new_batch_preserves_order():
    async def run():
        entered = asyncio.Event()
        release = asyncio.Event()
        seen = []

        async def echo(request):
            body = await request.read()
            seen.append(body)
            if body == b"bad":
                await entered.wait()
                return web.Response(status=500)
            if body == b"slow":
                entered.set()
                await release.wait()
            if body == b"one":
                await asyncio.sleep(0.01)
            return web.Response(body=body)

        async with (
            _server(echo) as a,
            _client(Endpoint(a), max_in_flight=2, timeout=2) as client,
        ):
            with pytest.raises(InferenceError, match="500"):
                await client.submit_batch(
                    "/generate", [b"slow", b"bad"], content_type="application/json"
                )
            assert seen.count(b"bad") == 1
            assert client.take_metrics()["cancelled"] == 1
            release.set()
            inputs = [b"one", b"two", b"three"]
            assert (
                await client.submit_batch(
                    "/generate", inputs, content_type="application/json"
                )
                == inputs
            )

    asyncio.run(run())


def test_response_limit_identity_timeout_and_redirects_never_replay_a_post():
    async def run():
        seen = []

        async def handle(request):
            body = await request.read()
            seen.append(body)
            if body == b"id":
                return web.Response(headers={"X-Request-ID": "wrong"})
            if body == b"wait":
                await asyncio.sleep(0.2)
            if body == b"redirect":
                raise web.HTTPTemporaryRedirect("/generate")
            if body == b"stream":
                resp = web.StreamResponse()
                await resp.prepare(request)
                await resp.write(body)
                return resp
            return web.Response(body=body)

        async with (
            _server(handle) as a,
            _client(Endpoint(a), max_response_bytes=3, max_in_flight=1) as client,
        ):
            for data, match in (
                (b"id", "ID"),
                (b"redirect", "307"),
                (b"stream", "max_response"),
                (b"long", "max_response"),
            ):
                with pytest.raises(InferenceError, match=match):
                    await _post(client, data)
                assert seen.count(data) == 1
            with pytest.raises(TimeoutError):
                await _post(client, b"wait", timeout=0.03)
            assert await _post(client, b"ok", timeout=1) == b"ok"
            assert seen.count(b"wait") == 1

    asyncio.run(run())


def test_temporary_token_is_scoped_to_one_endpoint_and_never_follows_redirects():
    async def run():
        received = []

        async def target(request):
            received.append(request.headers.get("Authorization"))
            return web.Response(body=b"target")

        async def source(request):
            received.append(request.headers["Authorization"])
            if request.path == "/redirect":
                raise web.HTTPTemporaryRedirect(other + "/target")
            return web.Response(body=b"ok")

        async with _server(target) as other, _server(source) as here:
            endpoint = Endpoint(here, token="test-ticket")
            assert "test-ticket" not in repr(endpoint)
            async with _client(endpoint, Endpoint(other)) as client:
                assert await client.health(url=here)
                assert await _post(client, url=here) == b"ok"
                assert await _post(client, url=other) == b"target"
                with pytest.raises(InferenceError, match="307"):
                    await client.submit(
                        "/redirect", b"", content_type="text/plain", url=here
                    )
                assert not await client.health("/redirect", url=here)
                assert received == [
                    "Bearer test-ticket",
                    "Bearer test-ticket",
                    None,
                    "Bearer test-ticket",
                    "Bearer test-ticket",
                ]

    asyncio.run(run())


def test_failed_warmup_reprobes_before_reuse_and_observes_remote_load(monkeypatch):
    now = 1.0
    monkeypatch.setattr(
        "rehearsal.serving.client.time", SimpleNamespace(monotonic=lambda: now)
    )

    async def run():
        nonlocal now
        probes = []
        ready = False
        load = 0

        async def local(request):
            if request.method == "GET":
                probes.append(request.path)
                return web.Response(
                    status=200 if ready else 503,
                    headers={"X-Rehearsal-In-Flight": str(load)},
                )
            return web.Response(body=b"local")

        async def remote(request):
            return web.Response(body=b"remote")

        async with (
            _server(local) as a,
            _server(remote) as b,
            _client(
                Endpoint(a, "here", replicas=2, micro_batch=2),
                Endpoint(b, "there"),
                node="here",
                load_ttl=0.08,
            ) as client,
        ):
            assert not await client.health("/warm", url=a)
            assert await _post(client) == b"remote"
            with pytest.raises(InferenceError, match="healthy"):
                await _post(client, url=a)
            assert probes == ["/warm"]
            ready = True
            now += 0.1
            results = await asyncio.gather(_post(client), _post(client))
            assert results == [b"local", b"local"]
            assert probes == ["/warm", "/warm"]
            load = 3
            assert await client.health("/warm", url=a)
            assert await _post(client) == b"local"
            load = 4
            assert await client.health("/warm", url=a)
            assert await _post(client) == b"remote"
            client.report_load(b, 2)
            assert await _post(client) == b"local"

    asyncio.run(run())


def test_unavailable_post_is_never_replayed_and_requires_a_healthy_probe():
    async def run():
        seen = []

        async def serve(request):
            seen.append(request.method)
            return web.Response(status=503 if len(seen) == 1 else 200)

        async with _server(serve) as url, _client(Endpoint(url)) as client:
            with pytest.raises(InferenceError, match="503"):
                await _post(client)
            with pytest.raises(InferenceError, match="healthy"):
                await _post(client)
            with pytest.raises(ValueError, match="specify a URL"):
                await _post(client, control=True)
            assert (
                await client.submit(
                    "/wake", b"", content_type="application/json", url=url, control=True
                )
                == b""
            )
            assert await client.health()
            assert await _post(client) == b""
            assert seen == ["POST", "POST", "GET", "POST"]

    asyncio.run(run())
