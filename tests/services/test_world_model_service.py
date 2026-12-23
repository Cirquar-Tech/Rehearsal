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

import asyncio
import threading
import time

import pytest
import torch

from rehearsal.core.world_model import BaseWorldModel
from rehearsal.core.world_model_io import (
    EMBODIMENT,
    WorldModelContext,
    WorldModelEnvOutput,
    advance_contexts,
)
from rehearsal.services.world_model import LocalWorldModelService, WorldModelClient

CHUNK, ACTION_DIM, FRAMES = 4, 2, 3


class FakeWorldModel(BaseWorldModel):
    """Frames carry their branch's id, so a mix-up between branches shows."""

    def __init__(self, *, delay_s: float = 0.0) -> None:
        super().__init__()
        self.delay_s = delay_s
        self.requests = []
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0

    def rollout(self, request):
        with self.lock:
            self.requests.append(request)
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            time.sleep(self.delay_s)
            ids = torch.tensor(
                [float(context.metadata["id"]) for context in request.contexts]
            )
            rows = len(ids)
            observations = [
                {
                    "image": ids.reshape(rows, 1).repeat(1, 5) * 10 + frame,
                    "task_descriptions": [
                        context.task_description for context in request.contexts
                    ],
                }
                for frame in range(FRAMES)
            ]
            return WorldModelEnvOutput(
                observations=observations,
                rewards=ids.reshape(rows, 1, 1).expand(rows, CHUNK, 1),
                truncations=ids >= 2,
                next_contexts=advance_contexts(
                    request.contexts, request.policy_actions, observations, 2
                ),
                metadata={"timing": {"engine_time": 0.5}},
            )
        finally:
            with self.lock:
                self.active -= 1


def _context(branch: int) -> WorldModelContext:
    return WorldModelContext(
        condition_observations=[{"image": torch.zeros(5)}],
        task_description=f"task {branch}",
        metadata={EMBODIMENT: "arm", "id": branch, "step_count": 0},
    )


def _actions(branch: int) -> torch.Tensor:
    return torch.full((CHUNK, ACTION_DIM), float(branch))


def _run(service, branches):
    async def main():
        return await asyncio.gather(
            *(service.step(_context(b), _actions(b)) for b in branches)
        )

    return asyncio.run(main())


def test_steps_are_batched_and_split_back_per_branch():
    model = FakeWorldModel()
    service = LocalWorldModelService(
        model, convert=lambda actions: actions * 2, max_batch=3, max_delay_s=30.0
    )
    try:
        steps = _run(service, [0, 1, 2])
        metrics = service.take_metrics()
    finally:
        service.close()

    (request,) = model.requests
    assert torch.equal(
        request.actions, torch.stack([_actions(b) * 2 for b in range(3)])
    )
    assert torch.equal(request.policy_actions[1], _actions(1))
    for branch, step in enumerate(steps):
        assert len(step.observations) == FRAMES
        assert step.observations[-1]["image"].shape == (1, 5)
        assert torch.all(step.observations[-1]["image"] == branch * 10 + FRAMES - 1)
        assert step.observations[0]["task_descriptions"] == [f"task {branch}"]
        assert step.next_context.metadata[EMBODIMENT] == "arm"
        assert step.next_context.metadata["id"] == branch
        assert step.next_context.metadata["step_count"] == CHUNK
        assert step.rewards.dtype == torch.float32
        assert torch.equal(step.rewards, torch.full((CHUNK,), float(branch)))
        # A [B] flag ends the whole chunk.
        assert torch.equal(step.truncations, torch.full((CHUNK,), branch >= 2))
        assert step.terminations is None
    assert metrics["perf/rollout/world_model/batches"] == 1.0
    assert metrics["perf/rollout/world_model/batch_size_max"] == 3.0
    assert metrics["perf/rollout/world_model/engine_time"] == pytest.approx(0.5)
    assert "perf/rollout/world_model/engine_time" not in service.take_metrics()


def test_concurrent_calls_overlap_up_to_the_limit():
    model = FakeWorldModel(delay_s=0.05)
    service = LocalWorldModelService(
        model, max_batch=1, max_delay_s=0.0, max_concurrency=2
    )
    try:
        steps = _run(service, [0, 1, 2, 3])
    finally:
        service.close()
    assert model.max_active == 2
    assert [step.next_context.metadata["id"] for step in steps] == [0, 1, 2, 3]


def test_model_stats_add_up_and_maxima_keep_the_largest():
    class StatsModel(FakeWorldModel):
        def rollout(self, request):
            output = super().rollout(request)
            branch = float(request.contexts[0].metadata["id"])
            output.metadata["stats"] = {
                "ik_failed_branches": 1.0,
                "ik_position_residual_max": 0.01 * (branch + 1),
            }
            return output

    service = LocalWorldModelService(StatsModel(), max_batch=1, max_delay_s=0.0)
    try:
        _run(service, [2, 0, 1])
        metrics = service.take_metrics()
    finally:
        service.close()
    assert metrics["perf/rollout/world_model/batches"] == 3.0
    assert metrics["perf/rollout/world_model/ik_failed_branches"] == 3.0
    assert metrics[
        "perf/rollout/world_model/ik_position_residual_max"
    ] == pytest.approx(0.03)


@pytest.mark.parametrize(
    ("policies", "engines", "replicas", "expected"),
    [
        (8, 8, 1, [4, 4]),
        (8, 4, 2, [4, 4]),
        (2, 6, 1, [3, 3, 2]),
    ],
)
def test_client_batches_share_pool_parallelism(policies, engines, replicas, expected):
    from rehearsal.services.world_model import WorldModelTransport
    from rehearsal.serving.client import Endpoint

    async def run():
        endpoints = [
            Endpoint(
                f"http://engine-{i}",
                replicas=replicas,
                micro_batch=4,
                capacity=8 * replicas,
            )
            for i in range(engines)
        ]
        options = WorldModelTransport(None, "least_in_flight", 5, 1 << 20, 1 << 20)
        client = WorldModelClient(
            endpoints, options=options, consumers=[policies] * engines
        )
        batches = []

        async def exchange(protocol, batch):
            assert protocol == "arm"
            batches.append(len(batch))
            return [row.context.metadata["id"] for row in batch]

        client._exchange = exchange
        try:
            rows = await asyncio.gather(
                *(client.step(_context(i), _actions(i)) for i in range(8))
            )
            assert rows == list(range(8))
            assert batches == expected
        finally:
            await client.close()

    asyncio.run(run())


def test_client_limits_remote_requests_and_keeps_reward_windows_local():
    from rehearsal.core.reward import REWARD_STATE
    from rehearsal.services.world_model import WorldModelTransport
    from rehearsal.serving.wm_http import WorldModelServer

    model = FakeWorldModel(delay_s=0.01)
    service = LocalWorldModelService(
        model, max_batch=1, max_delay_s=0, max_concurrency=8
    )

    async def infer(context, actions):
        assert REWARD_STATE not in context.metadata
        assert actions.device.type == "cpu"
        return await service.step(context, actions)

    server = WorldModelServer(
        infer,
        replicas=2,
        micro_batch=2,
        capacity=8,
        protocols=("arm",),
        max_bytes=1 << 20,
        max_response_bytes=1 << 20,
        timeout=5,
    )
    server.set_ready(True)

    async def generate():
        options = WorldModelTransport(None, "least_in_flight", 5, 1 << 20, 1 << 20)
        client = WorldModelClient([server.endpoint], options=options, consumers=[4])
        assert client.max_in_flight == 2
        contexts = [_context(i) for i in range(7)]
        for context in contexts:
            context.metadata[REWARD_STATE] = object()
        try:
            rows = await asyncio.gather(
                *(
                    client.step(context, _actions(i))
                    for i, context in enumerate(contexts)
                )
            )
            assert [r.next_context.metadata["id"] for r in rows] == list(range(7))
            assert [r.rewards[0].item() for r in rows] == list(range(7))
            assert all(REWARD_STATE in context.metadata for context in contexts)
        finally:
            await client.close()

    try:
        asyncio.run(generate())
        assert model.max_active == 2
    finally:
        server.close()
        service.close()
