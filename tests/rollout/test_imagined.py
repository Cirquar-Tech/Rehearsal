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

"""The imagined rollout function on fake models: batching across chunks,
per-chunk reward outputs and the rules that end a chunk."""

import asyncio

import pytest
import torch
from _fakes.rollout import (
    FakePolicy,
    FakeRewardModel,
    FakeSource,
    FakeWindowRewardModel,
    FakeWorldModel,
)

from rehearsal.core.world_model_io import (
    EMBODIMENT,
    ROLLOUT_CHUNK_INDEX,
    WorldModelContext,
)
from rehearsal.rollout.contexts import GroupPlan, MultiEmbodimentContextSource
from rehearsal.rollout.imagined import (
    ChunkEnd,
    EmbodimentOptions,
    EmbodimentRollout,
    PendingChunk,
    RolloutEnv,
    chunk_end,
    imagined_rollout,
    settle_sample,
    verdict_valid,
)
from rehearsal.rollout.sample import ChunkStep, Sample
from rehearsal.services import (
    LocalPolicyService,
    LocalWorldModelService,
)
from rehearsal.services.reward import RewardScore, RewardService
from rehearsal.services.world_model import WorldModelStep


def _robot(max_chunks):
    return EmbodimentRollout(
        EmbodimentOptions(
            max_chunks=max_chunks,
            max_episode_steps=0,
            video_view_size=None,
            video_fps=10,
        )
    )


def _new(*, critic, group_size, scores, max_chunks=3, source=None, max_batch=8):
    local = source or FakeSource()
    source = MultiEmbodimentContextSource({"realworld": local})
    world_model = FakeWorldModel(scores=scores)
    services = [
        LocalPolicyService(FakePolicy(), max_batch=max_batch, max_delay_s=0.01),
        LocalWorldModelService(world_model, max_batch=max_batch, max_delay_s=0.01),
        RewardService(FakeRewardModel(), max_batch=max_batch, max_delay_s=0.01),
    ]
    # Awake: each chunk is scored as it is generated.
    services[2].awake = True
    env = RolloutEnv(
        source=source,
        policy=services[0],
        world_model=services[1],
        reward=None if scores else services[2],
        embodiments={"realworld": _robot(max_chunks)},
        bootstrap=critic,
    )
    plans = [
        GroupPlan(group_id=(5, i), anchor=ref, seeds=tuple(range(group_size)))
        for i, ref in enumerate(source.anchors())
    ]
    try:
        groups = asyncio.run(imagined_rollout(env, plans))
    finally:
        env.close()
        for service in services:
            service.close()
    return groups, world_model.seen, local.builds


class LargeFirstFrames(FakeSource):
    """Contexts whose recorded frame is larger than the world model's."""

    def build(self, anchor):
        built = super().build(anchor)
        (observation,) = built.condition_observations
        observation = {
            **observation,
            "images": {"head": torch.zeros(1, 4, 4, 3, dtype=torch.uint8)},
        }
        return WorldModelContext(
            condition_observations=[observation],
            task_description=built.task_description,
            metadata=built.metadata,
        )


def test_first_frames_of_another_size_are_batched_apart():
    # Small batches put branches at different chunks in the same queue: the
    # services must not join the recorded frame with the world model's.
    expected, _, _ = _new(critic=True, group_size=2, scores=False)
    groups, _, _ = _new(
        critic=True,
        group_size=2,
        scores=False,
        source=LargeFirstFrames(),
        max_batch=3,
    )
    for got, want in zip(groups, expected, strict=True):
        for sample, reference in zip(got, want, strict=True):
            assert sample.length == reference.length
            assert [step.reward for step in sample.steps] == pytest.approx(
                [step.reward for step in reference.steps]
            )


def test_reward_outputs_are_kept_per_chunk():
    groups, _, _ = _new(critic=False, group_size=1, scores=False)
    sample = groups[0][0]
    assert len(sample.metadata["reward_info"]) == sample.length
    assert set(sample.metadata["reward_info"][0]) == {"final"}
    assert sample.metadata["seed"] == 0


def _step(**flags) -> WorldModelStep:
    return WorldModelStep(
        observations=[{}],
        next_context=WorldModelContext(),
        **flags,
    )


def _flags(*values) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.bool)


@pytest.mark.parametrize(
    "step,score,terminated,truncated",
    [
        # The world model scores: its terminations end it.
        (_step(rewards=torch.ones(2), terminations=_flags(0, 1)), None, True, False),
        (_step(rewards=torch.ones(2), terminations=_flags(0, 0)), None, False, False),
        (_step(rewards=torch.ones(2)), None, False, False),
        # The reward model scores: its terminations end it.
        (_step(), RewardScore(torch.ones(2), terminations=_flags(0, 1)), True, False),
        (_step(), RewardScore(torch.ones(2)), False, False),
        # The world model's own terminations add to the reward model's...
        (
            _step(terminations=_flags(1, 0)),
            RewardScore(torch.ones(2), terminations=_flags(0, 0)),
            True,
            False,
        ),
        # ...and its truncations only truncate.
        (
            _step(truncations=_flags(0, 1)),
            RewardScore(torch.ones(2), terminations=_flags(0, 0)),
            False,
            True,
        ),
    ],
)
def test_chunk_end_rules(step, score, terminated, truncated):
    end = chunk_end(
        step, score, context=WorldModelContext(), width=2, max_episode_steps=0
    )
    assert (end.terminated, end.truncated) == (terminated, truncated)
    assert end.rewards.dtype == torch.float32


def test_a_time_limit_truncates_contexts_without_a_horizon():
    context = WorldModelContext(metadata={"step_count": 6})
    end = chunk_end(
        _step(rewards=torch.zeros(2)),
        None,
        context=context,
        width=2,
        max_episode_steps=8,
    )
    assert end.truncated and not end.terminated


def test_the_policy_sees_the_subtask_its_window_judges():
    from rehearsal.data.anchors import SUBTASK

    env = RolloutEnv(
        source=None,
        policy=None,
        world_model=None,
        reward=None,
        embodiments={"realworld": _robot(2)},
    )
    observation = {
        "images": {"left": torch.zeros(1, 2, 2, 3, dtype=torch.uint8)},
        "states": torch.zeros(1, 3),
        "task_descriptions": ["Open the cabinet."],
        "recorded_pose": torch.zeros(1, 7),
    }
    try:
        plain = env.policy_observation(
            observation, WorldModelContext(metadata={EMBODIMENT: "realworld"})
        )
        window = env.policy_observation(
            observation,
            WorldModelContext(
                metadata={
                    EMBODIMENT: "realworld",
                    SUBTASK: {"key": "T/OpenCabinet/execute", "goal": "open it"},
                }
            ),
        )
    finally:
        env.close()
    assert set(plain) == {"images", "states", "task_descriptions", "embodiments"}
    assert plain["embodiments"] == window["embodiments"] == ["realworld"]
    assert window["subtask_descriptions"] == ["T/OpenCabinet/execute (goal: open it)"]
    assert "subtask_descriptions" not in observation


class _TruncatingWorldModel(FakeWorldModel):
    """Truncates odd anchors' branches at the end of their first chunk."""

    def rollout(self, request):
        output = super().rollout(request)
        rows, width = len(request.contexts), int(request.policy_actions.shape[1])
        output.truncations = torch.zeros(rows, width, dtype=torch.bool)
        for index, item in enumerate(request.contexts):
            first = int(item.metadata.get(ROLLOUT_CHUNK_INDEX, 0)) == 0
            output.truncations[index, -1] = (
                first and item.metadata["anchor_id"] % 2 == 1
            )
        return output


def test_a_branch_that_ends_before_its_window_is_complete_is_ignored():
    source = MultiEmbodimentContextSource({"realworld": FakeSource()})
    services = [
        LocalPolicyService(FakePolicy(), max_batch=8, max_delay_s=0.01),
        LocalWorldModelService(_TruncatingWorldModel(), max_batch=8, max_delay_s=0.01),
        RewardService(FakeWindowRewardModel(), max_batch=8, max_delay_s=0.01),
    ]
    services[2].awake = True
    env = RolloutEnv(
        source=source,
        policy=services[0],
        world_model=services[1],
        reward=services[2],
        embodiments={"realworld": _robot(2)},
        bootstrap=False,
    )
    plans = [
        GroupPlan(group_id=(1, i), anchor=ref, seeds=(0,))
        for i, ref in enumerate(source.anchors())
    ]
    try:
        groups = asyncio.run(imagined_rollout(env, plans))
    finally:
        env.close()
        for service in services:
            service.close()
    for plan, group in zip(plans, groups, strict=True):
        (sample,) = group
        if plan.anchor.index % 2:
            # Truncated after one chunk: the two-chunk window is never judged.
            assert len(sample.steps) == 1 and sample.steps[0].truncated
            assert not sample.reward_valid
        else:
            assert len(sample.steps) == 2 and sample.reward_valid


@pytest.mark.parametrize(
    ("pending", "truncated", "valid"),
    [
        (False, False, True),
        (True, False, True),
        (False, True, True),
        (True, True, False),
    ],
)
def test_a_pending_verdict_counts_only_while_the_branch_goes_on(
    pending, truncated, valid
):
    end = ChunkEnd(
        rewards=torch.zeros(2),
        terminations=_flags(0, 0),
        truncations=_flags(0, int(truncated)),
    )
    score = RewardScore(torch.zeros(2), pending=pending)
    assert verdict_valid(score, end) is valid
    # The deferred path settles the same way.
    done = asyncio.Future(loop=asyncio.new_event_loop())
    done.set_result(score)
    record = PendingChunk(done, end)
    step = ChunkStep(
        policy_inputs={},
        actions=torch.zeros(2, 1),
        logprob=None,
        value=None,
        reward=0.0,
        terminated=False,
        truncated=truncated,
        policy_version=0,
    )
    sample = Sample(
        uid="u",
        embodiment="realworld",
        group=(0, 0),
        member=0,
        task_id=0,
        steps=[step],
        metadata={"reward_info": [{}]},
    )
    assert settle_sample(sample, [record]).reward_valid is valid
