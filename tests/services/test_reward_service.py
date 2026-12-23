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

import pytest
import torch

from rehearsal.core.reward import BaseRewardModel, WorldRewardOutput
from rehearsal.core.world_model_io import EMBODIMENT, WorldModelContext
from rehearsal.services.reward import RewardService, split_aux
from rehearsal.services.world_model import WorldModelStep

CHUNK, FRAMES = 3, 2


class FakeRewardModel(BaseRewardModel):
    """Scores a branch by its id and carries state on its next context."""

    def __init__(self, *, width: int = CHUNK) -> None:
        super().__init__()
        self.width = width
        self.requests = []

    def request_metadata(
        self, *, current_obs, actions, output, contexts, scoring_indices
    ):
        ids = []
        for index in scoring_indices:
            branch = contexts[index].metadata["id"]
            output.next_contexts[index].metadata["pending"] = f"window {branch}"
            ids.append(branch)
        return {"ids": ids}

    def score(self, request):
        self.requests.append(request)
        ids = torch.tensor(request.metadata["ids"], dtype=torch.float32)
        rows = len(ids)
        rewards = torch.zeros(rows, self.width)
        rewards[:, -1] = ids
        terminations = torch.zeros(rows, self.width, dtype=torch.bool)
        terminations[:, -1] = ids == 1
        return WorldRewardOutput(
            rewards=rewards,
            terminations=terminations,
            metrics={"mean": ids.mean()},
            aux={
                "results": [{"branch": int(branch)} for branch in ids],
                "frame_probabilities": ids.reshape(rows, 1).repeat(1, FRAMES),
                "token_id": 5,
                "scored_frame_count": torch.tensor(4.0),
            },
        )

    def consume_timing(self):
        return {"http_time": 0.25}


def _context(branch: int, **metadata) -> WorldModelContext:
    return WorldModelContext(
        task_description=f"task {branch}",
        metadata={EMBODIMENT: "arm", "id": branch, **metadata},
    )


def _step(branch: int, frames: int = FRAMES) -> WorldModelStep:
    return WorldModelStep(
        observations=[
            {"image": torch.full((1, 4), float(branch * 10 + frame))}
            for frame in range(frames)
        ],
        next_context=_context(branch, step_count=CHUNK),
    )


def _awake(model, **options) -> RewardService:
    """A service whose reward model is awake: it scores as requests come."""
    service = RewardService(model, **options)
    service.awake = True
    return service


async def _scored(service, **chunk):
    return await (await service.request(**chunk))


def _score(service, branches, steps=None):
    steps = steps or {branch: _step(branch) for branch in branches}

    async def main():
        return await asyncio.gather(
            *(
                _scored(
                    service,
                    observation={"image": torch.full((1, 4), float(branch))},
                    policy_actions=torch.full((CHUNK, 2), float(branch)),
                    step=steps[branch],
                    context=_context(branch),
                )
                for branch in branches
            )
        )

    try:
        return asyncio.run(main()), steps
    finally:
        service.close()


def test_branches_are_scored_in_one_request_and_split_back():
    model = FakeRewardModel()
    service = _awake(model, max_batch=3, max_delay_s=30.0)
    scores, steps = _score(service, [0, 1, 2])

    (request,) = model.requests
    assert request.embodiment == "arm"
    assert request.task_descriptions == ["task 0", "task 1", "task 2"]
    assert torch.equal(request.observations["image"][:, 0], torch.tensor([0.0, 1, 2]))
    assert torch.equal(
        request.next_observations[-1]["image"][:, 0], torch.tensor([1.0, 11, 21])
    )
    assert request.actions.shape == (3, CHUNK, 2)
    for branch, score in enumerate(scores):
        assert score.rewards.dtype == torch.float32
        assert torch.equal(score.rewards, torch.tensor([0.0, 0.0, float(branch)]))
        assert torch.equal(
            score.terminations, torch.tensor([False, False, branch == 1])
        )
        assert score.aux["results"] == {"branch": branch}
        assert torch.equal(
            score.aux["frame_probabilities"], torch.full((FRAMES,), float(branch))
        )
        # Values describing the whole batch are not per-branch outputs.
        assert "token_id" not in score.aux
        assert "scored_frame_count" not in score.aux
        # State a protocol carries to the next chunk lands on the branch's own
        # next context.
        assert steps[branch].next_context.metadata["pending"] == f"window {branch}"


def test_reward_timing_is_reported_per_service():
    service = _awake(FakeRewardModel(), max_batch=1, max_delay_s=0.0)

    async def main():
        await asyncio.gather(
            *(
                _scored(
                    service,
                    observation={"image": torch.zeros(1, 4)},
                    policy_actions=torch.zeros(CHUNK, 2),
                    step=_step(branch),
                    context=_context(branch),
                )
                for branch in range(2)
            )
        )
        return service.take_metrics()

    try:
        metrics = asyncio.run(main())
    finally:
        service.close()
    assert metrics["perf/rollout/reward/batches"] == 2.0
    assert metrics["perf/rollout/reward/http_time"] == pytest.approx(0.5)
    # The model's own metric, averaged over the scored chunks (ids 0 and 1).
    assert metrics["rollout/reward/mean"] == pytest.approx(0.5)
    # Nothing ran since: nothing to report.
    assert service.take_metrics() == {}


def test_reward_outputs_must_cover_the_chunk():
    service = _awake(FakeRewardModel(width=CHUNK + 1), max_batch=1, max_delay_s=0.0)
    with pytest.raises(RuntimeError, match="chunk-shaped rewards"):
        _score(service, [0])


def test_branches_of_other_shapes_are_scored_apart():
    # A branch's first chunk starts from the dataset's frame, later ones from
    # the world model's, which may differ in size or frame count.
    model = FakeRewardModel()
    service = _awake(model, max_batch=4, max_delay_s=0.05)
    width = {0: 4, 1: 4, 2: 8, 3: 8}
    steps = {0: _step(0), 1: _step(1, frames=FRAMES + 1), 2: _step(2), 3: _step(3)}

    async def main():
        return await asyncio.gather(
            *(
                _scored(
                    service,
                    observation={"image": torch.full((1, width[branch]), 1.0)},
                    policy_actions=torch.zeros(CHUNK, 2),
                    step=steps[branch],
                    context=_context(branch),
                )
                for branch in range(4)
            )
        )

    try:
        scores = asyncio.run(main())
    finally:
        service.close()
    assert sorted(request.metadata["ids"] for request in model.requests) == [
        [0],
        [1],
        [2, 3],
    ]
    for branch, score in enumerate(scores):
        assert score.rewards[-1] == float(branch)


def test_split_aux_keeps_only_per_branch_entries():
    aux = {
        "rows": torch.arange(6).reshape(2, 3),
        "items": ["a", "b"],
        "batch_scalar": torch.tensor(1.0),
        "other_length": [1, 2, 3],
        "constant": 7,
    }
    first, second = split_aux(aux, 2)
    assert set(first) == {"rows", "items"}
    assert torch.equal(second["rows"], torch.tensor([3, 4, 5]))
    assert second["items"] == "b"


def test_requests_wait_for_the_reward_model_and_carry_their_state_at_once():
    """Asleep, a request's metadata (and the state it writes into the next
    context) comes at once; its score waits until flush, in one batch."""
    model = FakeRewardModel()
    service = RewardService(model, max_batch=4, max_delay_s=0.01)
    steps = {branch: _step(branch) for branch in range(3)}

    async def main():
        futures = await asyncio.gather(
            *(
                service.request(
                    observation={"image": torch.full((1, 4), float(branch))},
                    policy_actions=torch.full((CHUNK, 2), float(branch)),
                    step=steps[branch],
                    context=_context(branch),
                )
                for branch in range(3)
            )
        )
        assert service.waiting == 3 and not model.requests
        assert not any(future.done() for future in futures)
        await service.flush()
        return [future.result() for future in futures]

    try:
        scores = asyncio.run(main())
    finally:
        service.close()
    assert service.waiting == 0 and len(model.requests) == 1
    for branch, score in enumerate(scores):
        assert torch.equal(score.rewards, torch.tensor([0.0, 0.0, float(branch)]))
        assert steps[branch].next_context.metadata["pending"] == f"window {branch}"


@pytest.mark.parametrize("reverse", [False, True])
def test_deferred_scores_preserve_each_requests_metadata(reverse):
    # All observations stack. Optional fields, lists and tensors from different
    # request batches still need compatible score batches, in either order.
    metadata = [
        {},
        {"bonus": [5.0]},
        {"bonus": torch.tensor([[1.0]])},
        {"bonus": torch.tensor([[2.0, 3.0]])},
        {"bonus": torch.tensor([[4.0]], dtype=torch.float64)},
    ]
    order = list(range(len(metadata)))
    if reverse:
        order.reverse()

    class Bonus(BaseRewardModel):
        def request_metadata(self, *, contexts, **kwargs):
            (context,) = contexts
            return metadata[context.metadata["id"]]

        def score(self, request):
            rows, width, _ = request.actions.shape
            bonus = torch.as_tensor(request.metadata.get("bonus", [0.0] * rows))
            total = bonus.reshape(rows, -1).sum(dim=1, keepdim=True)
            return WorldRewardOutput(rewards=total.expand(rows, width))

    async def score(deferred):
        service = RewardService(Bonus(), max_batch=len(order), max_delay_s=0.005)
        service.awake = not deferred
        try:
            futures = []
            for branch in order:
                # Await metadata separately so flush can regroup these requests.
                future = await service.request(
                    observation={"image": torch.zeros(1, 4)},
                    policy_actions=torch.zeros(CHUNK, 2),
                    step=_step(branch),
                    context=_context(branch),
                )
                futures.append(future)
                if not deferred:
                    await future
            if deferred:
                service.awake = True
                await service.flush()
            assert service.take_metrics()["perf/rollout/reward/batches"] == len(order)
            return [future.result().rewards[0].item() for future in futures]
        finally:
            service.close()

    expected = [0, 5, 1, 5, 4]
    assert (
        asyncio.run(score(False))
        == asyncio.run(score(True))
        == [expected[i] for i in order]
    )
