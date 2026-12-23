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

"""Compare pinned, independent and centralized WM dispatch over loopback HTTP.

Run python -m tools.benchmark_wm_http --scenario all. Each client sends fixed
waves of concurrent branches independently to keep batch sizes comparable.
Each host sleeps per branch, with one wave of concurrent execution slots.
Additional admitted branches wait for a free slot. This CPU test has no
model, GPU or Ray allocation.
Time includes opening HTTP connections. Percentiles are the worst per-client
values. Control call times are summed across workers and reserve includes queueing.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import Counter
from contextlib import AsyncExitStack

import torch

from rehearsal.core.world_model_io import (
    ROLLOUT_CHUNK_INDEX,
    WorldModelContext,
    advance_contexts,
)
from rehearsal.services.world_model import (
    WorldModelClient,
    WorldModelStep,
    WorldModelTransport,
)
from rehearsal.serving import wire
from rehearsal.serving.wm_http import WorldModelServer, pack_step
from rehearsal.serving.wm_router import PolicyRoute, WMRouterServer

SCENARIOS = ("uniform", "skewed", "slow", "early")
POLICIES = ("least_in_flight", "round_robin", "power_of_two")


def response(context, actions, image):
    frames = [{"images": image, "states": row.unsqueeze(0)} for row in actions]
    (following,) = advance_contexts([context], actions.unsqueeze(0), frames, 5)
    return WorldModelStep(frames, following)


def workload(scenario, args):
    """Same branch IDs, client assignments and lengths across routing modes."""
    jobs = [[] for _ in range(args.clients)]
    for i in range(args.branches):
        skewed = scenario == "skewed" and i >= (args.branches + 1) // 2
        client = 0 if skewed else i % args.clients
        chunks = 1 if scenario == "early" and i % 2 else args.chunks
        jobs[client].append((i, chunks))
    return jobs


def metrics(workers):
    """Sum counters and elapsed work across clients, report the worst tail."""
    totals = {"wm_http": {}, "wm_router": {}}
    for worker in workers:
        for key, value in worker.take_metrics().items():
            namespace, name = key.split("/")[-2:]
            group = totals[namespace]
            prior = group.get(name, 0)
            if name.endswith("_max") or name.startswith(
                ("p50_", "p95_", "p99_", "branch_p")
            ):
                group[name] = max(prior, value)
            else:
                group[name] = prior + value
    return totals["wm_http"], totals["wm_router"]


async def measure(mode, policy, scenario, args):
    hits = [0] * args.engines
    waited = [0] * args.engines
    wave = args.replicas * args.micro_batch
    last_finish = [0.0] * args.engines
    image = torch.zeros((1, 3, args.size, args.size, 3), dtype=torch.uint8)
    actions = torch.zeros((20, 14))
    sample = response(WorldModelContext(), actions, image)
    full = wire.encode({**vars(sample), "next_context": vars(sample.next_context)})
    saved = len(full) - len(wire.encode(pack_step(sample)))
    del full

    def host(rank):
        delay = args.slow_ms if scenario == "slow" and rank == 0 else args.fast_ms
        slots = asyncio.Semaphore(wave)

        async def step(ctx, act):
            hits[rank] += 1
            if slots.locked():
                waited[rank] += 1
            async with slots:
                await asyncio.sleep(delay / 1000)
            result = response(ctx, act, image)
            last_finish[rank] = time.perf_counter() - start
            return result

        return step

    async def run(client, jobs):
        contexts = {i: sample.next_context.with_metadata({"id": i}) for i, _ in jobs}

        async def advance(index, chunk):
            context = contexts[index]
            context.metadata[ROLLOUT_CHUNK_INDEX] = chunk
            result = await client.step(
                context, actions + index, branch_id=str(index), seed=index
            )
            contexts[index] = context = result.next_context
            if (
                context.metadata["id"] != index
                or context.condition_observations[-1]["states"][0].item() != index
            ):
                raise RuntimeError("WM replies changed branch identity.")

        for chunk in range(args.chunks):
            active = [i for i, length in jobs if chunk < length]
            for offset in range(0, len(active), args.concurrency):
                async with asyncio.TaskGroup() as wave:
                    for i in active[offset : offset + args.concurrency]:
                        wave.create_task(advance(i, chunk))

    async with AsyncExitStack() as stack:
        options = WorldModelTransport(
            args.concurrency, policy, 60, 256 << 20, 512 << 20
        )
        router = None
        if mode == "central":
            router = WMRouterServer(
                max_bytes=options.max_bytes, policy=policy, timeout=60
            )
            stack.callback(router.close)

        servers = []
        for rank in range(args.engines):
            server = WorldModelServer(
                host(rank),
                replicas=args.replicas,
                micro_batch=args.micro_batch,
                capacity=2 * wave,
                protocols=("",),
                max_bytes=options.max_bytes,
                max_response_bytes=options.max_response_bytes,
                timeout=options.request_timeout_s,
                router=router.endpoint if router else None,
                engine_id=rank,
            )
            stack.callback(server.close)
            server.set_ready(True)
            servers.append(server)

        endpoints = [server.endpoint for server in servers]
        routes = [list(range(args.engines)) for _ in range(args.clients)]
        if mode == "pinned":
            # Adjacent clients share one multi-card engine in colocated layouts.
            routes = [
                [i * args.engines // args.clients]
                if args.clients >= args.engines
                else list(range(i, args.engines, args.clients))
                for i in range(args.clients)
            ]
        if router:
            router.configure(endpoints, routes, [endpoints[0].node] * args.clients)
            router.open()

        consumers = Counter(e for route in routes for e in route)
        clients = []
        for i, route in enumerate(routes):
            client = WorldModelClient(
                [endpoints[e] for e in route],
                options=options,
                consumers=[consumers[e] for e in route],
                route=PolicyRoute(router.endpoint, i, tuple(route)) if router else None,
            )
            stack.push_async_callback(client.close)
            clients.append(client)

        jobs = workload(scenario, args)
        demand = [sum(length for _, length in group) for group in jobs]
        start = time.perf_counter()
        async with asyncio.TaskGroup() as group:
            for client, rows in zip(clients, jobs, strict=True):
                group.create_task(run(client, rows))
        if router:
            router.drain()
        elapsed = time.perf_counter() - start

        if sum(hits) != sum(demand):
            raise RuntimeError("Incorrect number of WM branch steps.")
        http, control = metrics(clients + servers + ([router] if router else []))
        return {
            "mode": mode,
            "policy": policy,
            "scenario": scenario,
            "seconds": elapsed,
            "chunks_per_sec": sum(hits) / elapsed,
            "per_client_chunks": demand,
            "per_host_branches": hits,
            "per_host_waited_branches": waited,
            "per_host_last_finish_s": last_finish,
            "history_bytes_saved_per_reply": saved,
            "metrics": http,
            "router_metrics": control,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--branches", type=int, default=12, help="Total across clients")
    parser.add_argument("--chunks", type=int, default=4)
    parser.add_argument("--concurrency", type=int, default=8, help="Per client")
    parser.add_argument("--fast-ms", type=float, default=5)
    parser.add_argument("--slow-ms", type=float, default=50)
    parser.add_argument("--clients", type=int, default=3)
    parser.add_argument("--engines", type=int, default=3)
    parser.add_argument("--replicas", type=int, default=1)
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--scenario", choices=(*SCENARIOS, "all"), default="slow")
    parser.add_argument(
        "--policy", choices=(*POLICIES, "all"), default="least_in_flight"
    )
    args = parser.parse_args()
    if (
        min(
            args.size,
            args.branches,
            args.chunks,
            args.concurrency,
            args.clients,
            args.engines,
            args.replicas,
            args.micro_batch,
        )
        < 1
        or min(args.fast_ms, args.slow_ms) < 0
    ):
        parser.error("Expected positive dimensions and nonnegative delays.")
    torch.set_num_threads(1)
    runs = [
        asyncio.run(measure(mode, policy, scenario, args))
        for scenario in (SCENARIOS if args.scenario == "all" else [args.scenario])
        for policy in (POLICIES if args.policy == "all" else [args.policy])
        for mode in ("pinned", "independent", "central")
    ]
    print(json.dumps({"inputs": vars(args), "runs": runs}, indent=2))
