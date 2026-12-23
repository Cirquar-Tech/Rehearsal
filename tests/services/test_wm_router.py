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

"""The scheduler sees reservations even before the first video POST arrives."""

import asyncio
from dataclasses import replace

import pytest

from rehearsal.serving.client import Endpoint, InferenceError
from rehearsal.serving.wm_router import RouterClient, WMRouterServer
from rehearsal.serving.wm_scheduler import WMScheduler


def _engine(index, *, node="a", dp=1, micro=4, protocols=("arm",)):
    return Endpoint(
        f"http://127.0.0.1:{9000 + index}",
        node=node,
        protocols=protocols,
        replicas=dp,
        micro_batch=micro,
        capacity=2 * dp * micro,
    )


def _scheduler(
    engines, *, policies=1, routes=None, max_bytes=1024, policy="least_in_flight"
):
    scheduler = WMScheduler(
        engines,
        routes or [list(range(len(engines)))] * policies,
        ["a"] * policies,
        max_bytes=max_bytes,
        policy=policy,
    )
    scheduler.open()
    return scheduler


@pytest.mark.parametrize(
    "policies,engines,dp,parts,expected",
    [
        (8, 8, 1, [4, 4], [8] * 8),
        (8, 4, 2, [4, 4], [16] * 4),
        (2, 6, 1, [3, 3, 2], [3, 3, 2, 3, 3, 2]),
    ],
)
def test_simultaneous_policies_see_all_grants_before_claim(
    policies, engines, dp, parts, expected
):
    async def run():
        scheduler = _scheduler(
            [_engine(i, dp=dp) for i in range(engines)], policies=policies
        )
        batches = [
            (f"{p}/{i}", p, n) for p in range(policies) for i, n in enumerate(parts)
        ]
        allocations = await asyncio.gather(
            *(scheduler.reserve(rid, p, "arm", n, 10, 2) for rid, p, n in batches)
        )
        loads = [0] * engines
        for (rid, _, n), engine in zip(batches, allocations, strict=True):
            loads[engine] += n
            scheduler.claim(rid, engine)
            scheduler.finish(rid, engine)
        assert loads == expected
        await scheduler.drain()
        assert scheduler.take_metrics()["perf/rollout/wm_router/branches"] == sum(
            expected
        )

    asyncio.run(run())


@pytest.mark.parametrize("policy", ["least_in_flight", "power_of_two", "round_robin"])
def test_placement_and_protocol_bound_choices_across_policies(policy):
    async def run():
        scheduler = _scheduler(
            [
                _engine(0, protocols=("a",)),
                _engine(1, node="b", protocols=("a", "b")),
                _engine(2, protocols=("b",)),
            ],
            policies=2,
            routes=[[0, 1], [0, 2]],
            policy=policy,
        )
        assert await scheduler.reserve("local", 0, "a", 4, 1, 2) == 0
        assert await scheduler.reserve("pinned", 1, "b", 4, 1, 2) == 2
        assert await scheduler.reserve("remote", 0, "b", 1, 1, 2) == 1
        with pytest.raises(InferenceError, match="protocol"):
            await scheduler.reserve("unsupported", 1, "other", 1, 1, 2)
        scheduler.abort()
        await scheduler.drain()

    asyncio.run(run())


def test_load_accounts_for_replica_capacity_and_rotates_ties():
    async def run():
        scheduler = _scheduler([_engine(0), _engine(1, dp=2)])
        assert [
            await scheduler.reserve(str(i), 0, "arm", 4, 1, 2) for i in range(3)
        ] == [
            1,
            0,
            1,
        ]
        scheduler.abort()
        scheduler = _scheduler([_engine(0), _engine(1)])
        for i in range(4):
            assert await scheduler.reserve(str(i), 0, "arm", 1, 1, 2) == i % 2
            scheduler.cancel(str(i))
        await scheduler.drain()

    asyncio.run(run())


def test_queue_skips_blocked_pool_and_returns_bytes_only_after_finish():
    async def run():
        scheduler = _scheduler(
            [_engine(0), _engine(1)], policies=2, routes=[[0], [0, 1]], max_bytes=10
        )
        assert await scheduler.reserve("first", 0, "arm", 1, 9, 2) == 0
        scheduler.claim("first", 0)
        blocked = asyncio.create_task(scheduler.reserve("second", 0, "arm", 1, 2, 2))
        await asyncio.sleep(0)
        assert await scheduler.reserve("other", 1, "arm", 2, 6, 2) == 1
        scheduler.cancel("first")
        assert not blocked.done()
        scheduler.cancel("other")
        with pytest.raises(InferenceError):
            scheduler.claim("other", 1)
        scheduler.finish("first", 0)
        scheduler.finish("first", 0)
        assert await blocked == 0
        scheduler.cancel("second")
        await scheduler.drain()
        assert scheduler.take_metrics()["perf/rollout/wm_router/queued_count"] == 1

    asyncio.run(run())


def test_drain_accepts_only_preexisting_work_and_preserves_engine_ownership():
    async def run():
        scheduler = _scheduler([_engine(0), _engine(1, node="b")])
        assert await scheduler.reserve("local", 0, "arm", 4, 1, 2) == 0
        assert await scheduler.reserve("remote", 0, "arm", 8, 1, 2) == 1
        scheduler.claim("remote", 1)
        waiting = asyncio.create_task(scheduler.reserve("pending", 0, "arm", 8, 1, 2))
        drain = asyncio.create_task(scheduler.drain())
        await asyncio.sleep(0)
        with pytest.raises(InferenceError, match="closed"):
            await scheduler.reserve("new", 0, "arm", 1, 1, 2)
        with pytest.raises(InferenceError, match="executing"):
            scheduler.finish("remote", 0)
        scheduler.cancel("local")
        assert await waiting == 0
        scheduler.claim("pending", 0)
        scheduler.finish("pending", 0)
        assert not drain.done()
        scheduler.finish("remote", 1)
        await asyncio.wait_for(drain, 2)

    asyncio.run(run())


def test_unclaimed_expiry_wakes_a_waiter_without_a_new_request():
    async def run():
        scheduler = _scheduler([_engine(0, micro=1)])
        await scheduler.reserve("unused", 0, "arm", 2, 1, 0.03)
        assert await scheduler.reserve("next", 0, "arm", 2, 1, 2) == 0
        with pytest.raises(InferenceError):
            scheduler.claim("unused", 0)
        scheduler.cancel("next")
        await scheduler.drain()

    asyncio.run(run())


def test_abort_stops_waiters_but_drains_the_executing_request():
    async def run():
        scheduler = _scheduler([_engine(0, micro=1)])
        await scheduler.reserve("busy", 0, "arm", 1, 1, 2)
        scheduler.claim("busy", 0)
        await scheduler.reserve("unused", 0, "arm", 1, 1, 2)
        waiting = asyncio.create_task(scheduler.reserve("waiting", 0, "arm", 1, 1, 2))
        await asyncio.sleep(0)
        scheduler.abort()
        with pytest.raises(TimeoutError):
            await waiting
        with pytest.raises(InferenceError):
            await scheduler.reserve("late", 0, "arm", 1, 1, 2)
        drain = asyncio.create_task(scheduler.drain())
        await asyncio.sleep(0)
        assert not drain.done()
        scheduler.finish("busy", 0)
        await asyncio.wait_for(drain, 2)
        scheduler.open()
        assert await scheduler.reserve("next", 0, "arm", 2, 1, 2) == 0
        scheduler.cancel("next")

    asyncio.run(run())


def test_router_http_shares_capacity_and_rejects_a_late_claim():
    async def run(server):
        first = RouterClient(server.endpoint, timeout=2)
        second = RouterClient(server.endpoint, timeout=2)
        wm = RouterClient(server.endpoint, timeout=2)
        invalid = RouterClient(replace(server.endpoint, token="invalid"), timeout=2)
        try:
            with pytest.raises(InferenceError, match="401"):
                await invalid.reserve("untrusted", 0, "arm", 1, 1, 2)
            assert await first.reserve("a", 0, "arm", 2, 2, 2) == 0
            await wm.claim("a", 0)
            await first.cancel("a")
            with pytest.raises(TimeoutError):
                await second.reserve("full", 1, "arm", 2, 2, 0.1)
            await wm.finish("a", 0)
            assert await second.reserve("b", 1, "arm", 2, 2, 2) == 0
            await second.cancel("b")
            with pytest.raises(InferenceError, match="409"):
                await wm.claim("b", 0)
        finally:
            await asyncio.gather(*(c.close() for c in [wm, first, second, invalid]))

    server = WMRouterServer(max_bytes=8, policy="least_in_flight", timeout=3)
    try:
        server.configure([_engine(0, micro=1)], [[0], [0]], ["a", "b"])
        server.open()
        asyncio.run(run(server))
        server.drain()
        metrics = server.take_metrics()
        assert metrics["perf/rollout/wm_router/requests"] == 2
        assert metrics["perf/rollout/wm_router/queued_count"] == 1
    finally:
        server.close()
