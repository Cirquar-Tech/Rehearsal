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

"""WM traffic over real loopback HTTP, including two successive chunks."""

import asyncio
import dataclasses
import threading
from contextlib import AsyncExitStack, asynccontextmanager

import numpy as np
import pytest
import torch

from rehearsal.core.reward import REWARD_STATE
from rehearsal.core.world_model_io import (
    EMBODIMENT,
    FIRST_FRAME,
    HISTORY_FRAMES,
    ROLLOUT_CHUNK_INDEX,
    WorldModelContext,
)
from rehearsal.services.world_model import (
    WorldModelClient,
    WorldModelStep,
    WorldModelTransport,
)
from rehearsal.serving import wire
from rehearsal.serving.client import InferenceClient, InferenceError
from rehearsal.serving.wm_http import WorldModelServer, pack_step, unpack_steps
from rehearsal.serving.wm_router import PolicyRoute, WMRouterServer

OPTIONS = WorldModelTransport(2, "least_in_flight", 5, 1 << 20, 1 << 20)
ROUTER = "perf/rollout/wm_router/"


def _context(**metadata):
    return WorldModelContext(metadata={EMBODIMENT: "arm", **metadata})


def serve(step, *, protocols=("arm",), capacity=4, **kwargs):
    server = WorldModelServer(
        step,
        replicas=1,
        micro_batch=2,
        capacity=capacity,
        protocols=protocols,
        max_bytes=OPTIONS.max_bytes,
        max_response_bytes=OPTIONS.max_response_bytes,
        timeout=OPTIONS.request_timeout_s,
        **kwargs,
    )
    server.set_ready(True)
    return server


@asynccontextmanager
async def routed(*steps, routes=((0,),), **kwargs):
    async with AsyncExitStack() as stack:
        router = WMRouterServer(
            max_bytes=OPTIONS.max_bytes,
            policy=OPTIONS.routing,
            timeout=OPTIONS.request_timeout_s,
        )
        stack.callback(router.close)
        servers = []
        for i, step in enumerate(steps):
            server = serve(step, router=router.endpoint, engine_id=i, **kwargs)
            stack.callback(server.close)
            servers.append(server)
        router.configure([s.endpoint for s in servers], routes, ["local"] * len(routes))
        router.open()

        def client(policy=0, **options):
            engines = routes[policy]
            instance = WorldModelClient(
                [servers[i].endpoint for i in engines],
                options=dataclasses.replace(OPTIONS, **options),
                consumers=[sum(i in route for route in routes) for i in engines],
                route=PolicyRoute(router.endpoint, policy, engines),
            )
            stack.push_async_callback(instance.close)
            return instance

        yield router, servers, client


async def wait_for_event(router, event):
    async with asyncio.timeout(2):
        while not router.take_metrics().get(ROUTER + event):
            await asyncio.sleep(0.01)


def test_numeric_wire_types_and_bounds():
    values = {
        "array": np.arange(24, dtype=np.uint8).reshape(2, 3, 4)[:, :, ::-1],
        "data": (
            torch.ones(4, 3, dtype=torch.bfloat16).T,
            torch.tensor(True),
            torch.empty(2, 0, dtype=torch.int64),
            np.zeros((), np.float16),
        ),
    }
    msg = wire.encode(values)
    other = wire.decode(msg)
    np.testing.assert_array_equal(other["array"], values["array"])
    assert isinstance(other["data"], tuple)
    for old, new in zip(values["data"], other["data"], strict=True):
        assert type(old) is type(new)
        torch.testing.assert_close(old, new)
    for invalid in (
        msg[:3],
        msg[:-1],
        msg + b"0",
        msg.replace(b"RWM1", b"RWM2"),
        msg.replace(b"|u1", b"|O1"),
    ):
        with pytest.raises(ValueError):
            wire.decode(invalid)
    with pytest.raises(TypeError):
        wire.encode(np.asarray([object()]))


def test_reply_identity_and_elision_preserve_private_custom_history():
    obs = {"image": torch.ones(1, 3, 64, 64, dtype=torch.uint8), "tasks": ["open"]}
    ctx = WorldModelContext([{"image": obs["image"][0].clone(), "tasks": "open"}])
    row = WorldModelStep(
        [obs], ctx, torch.tensor([1.0]), torch.tensor([True]), torch.tensor([False])
    )
    compact = pack_step(row)
    assert compact["next_context"]["condition_observations"] == 1
    assert (
        len(wire.encode(compact))
        < len(wire.encode({**vars(row), "next_context": vars(ctx)})) - 12000
    )
    ctx.condition_observations[0]["image"].zero_()
    custom = pack_step(row)
    reply = wire.encode([("b", custom), ("a", compact)])
    left, right = unpack_steps(reply, ["a", "b"])
    left.observations[0]["image"].zero_()
    assert left.next_context.condition_observations[0]["image"].all()
    assert not right.next_context.condition_observations[0]["image"].any()
    assert (
        left.terminations.item()
        and not left.truncations.item()
        and left.rewards.item() == 1
    )
    with pytest.raises(InferenceError, match="duplicate"):
        unpack_steps(wire.encode([("b", custom), ("b", compact)]), ["a", "b"])
    with pytest.raises(InferenceError, match="count"):
        unpack_steps(reply, ["a"])


def test_two_chunks_interleaved_with_per_branch_memory_and_failure():
    async def step(context, actions):
        meta = context.metadata
        branch = meta["id"]
        if branch == 3:
            raise RuntimeError("test failure")
        assert REWARD_STATE not in meta
        assert actions.item() == branch
        if meta[ROLLOUT_CHUNK_INDEX] == 0:
            assert meta.pop(FIRST_FRAME).item() == branch
            meta["memory"] = meta.pop(HISTORY_FRAMES) + 1
        else:
            assert FIRST_FRAME not in meta and HISTORY_FRAMES not in meta
            assert meta["memory"].item() == branch + 1
            meta["memory"] += 1
        return WorldModelStep([{"state": actions}], context)

    async def run(server):
        client = WorldModelClient(
            [server.endpoint], options=dataclasses.replace(OPTIONS, max_in_flight=4)
        )
        try:
            contexts = [
                WorldModelContext(
                    metadata={
                        EMBODIMENT: env,
                        "id": i,
                        HISTORY_FRAMES: np.array([i]),
                        FIRST_FRAME: torch.tensor(i),
                    }
                )
                for i, env in enumerate(("a", "b", "a", "a"))
            ]
            for index in range(2):
                for ctx in contexts:
                    ctx.metadata[ROLLOUT_CHUNK_INDEX] = index
                    ctx.metadata[REWARD_STATE] = object()
                results = await asyncio.gather(
                    *(
                        client.step(ctx, torch.tensor([[i]]))
                        for i, ctx in enumerate(contexts)
                    ),
                    return_exceptions=True,
                )
                if index == 0:
                    assert isinstance(results.pop(), InferenceError)
                assert all(REWARD_STATE in ctx.metadata for ctx in contexts)
                contexts = [result.next_context for result in results]
                assert [c.metadata["memory"].item() for c in contexts] == [
                    index + 1,
                    index + 2,
                    index + 3,
                ]
                assert [c.metadata[EMBODIMENT] for c in contexts] == ["a", "b", "a"]
            metrics = client.take_metrics()
            assert metrics["perf/rollout/wm_http/branches"] == 7
            assert metrics["perf/rollout/wm_http/requests"] == 5
            assert metrics["perf/rollout/wm_http/branch_errors"] == 1
        finally:
            await client.close()

    server = serve(step, protocols=("a", "b"))
    try:
        asyncio.run(run(server))
    finally:
        server.close()


def test_missing_robot_does_not_consume_an_admission_slot():
    async def step(ctx, actions):
        return WorldModelStep([], ctx)

    async def run():
        async with routed(step) as (_, _, make_client):
            client = make_client(max_in_flight=1)
            actions = torch.zeros(1, 1)
            with pytest.raises(KeyError, match=EMBODIMENT):
                await client.step(WorldModelContext(), actions)
            result = await client.step(_context(), actions)
            assert result.next_context.metadata[EMBODIMENT] == "arm"

    asyncio.run(run())


def test_sleep_drains_cancelled_request_before_releasing_host():
    active = threading.Event()
    finish = threading.Event()

    async def step(ctx, actions):
        active.set()
        await asyncio.to_thread(finish.wait, 5)
        return WorldModelStep([], ctx)

    async def run(server):
        client = WorldModelClient([server.endpoint], options=OPTIONS)
        probe = InferenceClient([dataclasses.replace(server.endpoint, token="bad")])
        try:
            assert not await probe.health()
            assert await client._http.health()
            call = asyncio.create_task(client.step(_context(), torch.zeros(1, 1)))
            assert await asyncio.to_thread(active.wait, 2)
            call.cancel()
            with pytest.raises(asyncio.CancelledError):
                await call
            draining = asyncio.create_task(asyncio.to_thread(server.set_ready, False))
            for _ in range(50):
                if not await client._http.health():
                    break
                await asyncio.sleep(0.01)
            assert not await client._http.health() and not draining.done()
            finish.set()
            await draining
            server.set_ready(True)
            assert await client._http.health()
            assert isinstance(
                await client.step(_context(), torch.zeros(1, 1)),
                WorldModelStep,
            )
        finally:
            finish.set()
            await probe.close()
            await client.close()

    server = serve(step)
    try:
        asyncio.run(run(server))
    finally:
        server.close()


def test_byte_budget_splits_bursts_and_recovers_after_oversized_branch():
    async def step(ctx, actions):
        return WorldModelStep([], ctx)

    async def run():
        async with routed(step) as (router, servers, make_client):
            client = make_client(max_bytes=1600)
            with pytest.raises(ValueError, match="max_bytes"):
                await client.step(_context(), torch.zeros(1, 500))
            await asyncio.gather(
                *(client.step(_context(), torch.zeros(1, 250)) for _ in range(2))
            )
            metrics = client.take_metrics()
            assert metrics["perf/rollout/wm_http/requests"] == 2
            assert metrics[ROUTER + "reserve_time"] > 0
            assert router.take_metrics()[ROUTER + "requests"] == 2
            server_metrics = servers[0].take_metrics()
            for name in ("admission_time", "claim_time", "finish_time"):
                assert server_metrics[ROUTER + name] > 0
            assert servers[0].take_metrics() == {}

    asyncio.run(run())


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("max_in_flight", 0),
        ("max_in_flight", True),
        ("max_bytes", -1),
        ("max_response_bytes", 0),
        ("routing", "sticky"),
        ("request_timeout_s", float("inf")),
    ],
)
def test_invalid_transport_budget(key, value):
    with pytest.raises(ValueError):
        dataclasses.replace(OPTIONS, **{key: value}).validate()


def test_timeout_does_not_replay_an_accepted_chunk():
    accepted = threading.Event()
    release = threading.Event()
    calls = []

    async def infer(ctx, actions):
        calls.append(actions.item())
        accepted.set()
        await asyncio.to_thread(release.wait, 3)
        return WorldModelStep([], ctx)

    async def run():
        async with routed(infer, routes=((0,), (0,)), capacity=1) as (
            router,
            _,
            client,
        ):
            first, second = client(request_timeout_s=0.3), client(1)
            try:
                with pytest.raises(TimeoutError):
                    await first.step(_context(), torch.ones(1, 1))
                assert accepted.is_set()
                next_step = asyncio.create_task(
                    second.step(_context(), torch.tensor([[2]]))
                )
                await wait_for_event(router, "queued_count")
                assert "perf/rollout/wm_http/requests" not in second.take_metrics()
                assert calls == [1]
                assert first.take_metrics()["perf/rollout/wm_http/branch_timeouts"] == 1
            finally:
                release.set()
            await next_step
            router.drain()
            assert calls == [1, 2]

    asyncio.run(run())


def test_shared_engine_ids_and_two_chunks_across_different_engines():
    busy = threading.Event()
    release = threading.Event()

    def engine(index):
        async def infer(ctx, actions):
            if actions.item() == -1:
                busy.set()
                await asyncio.to_thread(release.wait, 3)
            else:
                assert ctx.metadata[ROLLOUT_CHUNK_INDEX] == actions.item()
                trace = ctx.metadata.setdefault("trace", [])
                trace.append(index)
                ctx.metadata[ROLLOUT_CHUNK_INDEX] += 1
            return WorldModelStep([{"state": actions}], ctx)

        return infer

    async def run():
        async with routed(engine(0), engine(1), routes=((1,), (1, 0)), capacity=1) as (
            router,
            _,
            client,
        ):
            pinned, shared = client(), client(1)
            blocker = asyncio.create_task(pinned.step(_context(), torch.tensor([[-1]])))
            try:
                assert await asyncio.to_thread(busy.wait, 2)
                ctx = _context(**{ROLLOUT_CHUNK_INDEX: 0})
                first = await shared.step(
                    ctx, torch.tensor([[0]]), branch_id="b", seed=7
                )
                assert first.next_context.metadata["trace"] == [0]
            finally:
                release.set()
            await blocker
            second = await shared.step(
                first.next_context, torch.tensor([[1]]), branch_id="b", seed=7
            )
            assert second.next_context.metadata["trace"] == [0, 1]
            assert second.observations[0]["state"].item() == 1
            assert router.take_metrics()[ROUTER + "requests"] == 3

    asyncio.run(run())


@pytest.mark.parametrize(
    ("cancel", "expected"),
    [("one", [0, 1]), ("split", [1]), ("all", []), ("close", [])],
)
def test_only_cancel_a_waiting_batch_when_all_members_leave(cancel, expected):
    busy = threading.Event()
    release = threading.Event()
    calls = []

    async def infer(ctx, actions):
        if actions.item() == -1:
            busy.set()
            await asyncio.to_thread(release.wait, 3)
        else:
            calls.append(actions.item())
        return WorldModelStep([{"state": actions}], ctx)

    async def run():
        async with routed(infer, routes=((0,), (0,)), capacity=2) as (
            router,
            _,
            client,
        ):
            # In the split case each branch has its own reservation.
            size = 1600 if cancel == "split" else OPTIONS.max_bytes
            first, second = client(), client(1, max_bytes=size)
            blocker = asyncio.gather(
                *(first.step(_context(), torch.tensor([[-1]])) for _ in range(2))
            )
            try:
                assert await asyncio.to_thread(busy.wait, 2)
                a, b = [
                    asyncio.create_task(
                        second.step(
                            _context(data=torch.zeros(250)),
                            torch.tensor([[i]]),
                        )
                    )
                    for i in range(2)
                ]
                await wait_for_event(router, "queued_count")
                a.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await a
                if cancel in ("close", "all"):
                    if cancel == "close":
                        await asyncio.wait_for(second.close(), timeout=2)
                    else:
                        b.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await b
                if cancel != "one":
                    await wait_for_event(router, "cancelled")
            finally:
                release.set()
            await blocker
            if expected:
                assert (await b).observations[0]["state"].item() == 1
            assert sorted(calls) == expected

    asyncio.run(run())


def test_rejected_post_releases_reservation_and_closed_router_does_not_fall_back():
    calls = []

    async def infer(ctx, actions):
        calls.append(actions.item())
        return WorldModelStep([], ctx)

    async def run():
        async with routed(infer, capacity=1) as (router, servers, make_client):
            client = make_client()
            servers[0].set_ready(False)
            with pytest.raises(InferenceError, match="503"):
                await client.step(_context(), torch.tensor([[0]]))
            assert router.take_metrics()[ROUTER + "cancelled"] == 1
            servers[0].set_ready(True)
            await client.step(_context(), torch.tensor([[1]]))
            router.drain()
            with pytest.raises(InferenceError, match="reserve"):
                await client.step(_context(), torch.tensor([[2]]))
            assert client.take_metrics()["perf/rollout/wm_http/requests"] == 2
            assert calls == [1]

    asyncio.run(run())
