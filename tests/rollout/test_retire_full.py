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

"""The ``retire_full`` sampler: anchors whose groups score full marks leave the
pool."""

import json

import pytest
import torch
from _fakes.recipe import on_defaults

from rehearsal.core.reward import FULL_MARKS
from rehearsal.data.anchors import AnchorRef
from rehearsal.rollout.contexts import (
    ContextsExhausted,
    ContextSpec,
    GroupOutcome,
    GroupPlan,
    resolve_sampler,
)
from rehearsal.rollout.planner import ContextPlanner
from rehearsal.rollout.sample import ChunkStep, Sample, SampleEnd
from rehearsal.rollout.samplers import RetireFullSampler, TaskUniformSampler, full_marks

TASKS = {"open": 4, "close": 2, "stack": 3}
#: Two members whose first chunk is an open window and second a scored one.
FULL = ((None, True), (None, True))
SHORT = ((None, True), (None, False))


def _refs() -> list[AnchorRef]:
    refs = []
    for task_id, (task, count) in enumerate(TASKS.items()):
        for frame in range(count):
            refs.append(
                AnchorRef(
                    key=f"{task}/0@{frame}", task=task, task_id=task_id, index=len(refs)
                )
            )
    return refs


def _outcome(anchor, marks, *, valid=True, index=0) -> GroupOutcome:
    """A group from ``anchor`` whose member ``i`` reports ``marks[i]`` per chunk."""
    members = len(marks)
    return GroupOutcome(
        plan=GroupPlan(group_id=(0, index), anchor=anchor, seeds=tuple(range(members))),
        scores=(0.0,) * members,
        chunk_rewards=tuple((0.0,) * len(chunks) for chunks in marks),
        ends=(SampleEnd.CUT,) * members,
        reward_info=tuple(tuple({FULL_MARKS: m} for m in chunks) for chunks in marks),
        reward_valid=(valid,) * members if isinstance(valid, bool) else tuple(valid),
    )


def _keys(draws) -> list[str]:
    return [draw.anchor.key for draw in draws]


def test_full_marks_need_every_member_and_every_scored_chunk():
    anchor = _refs()[0]
    assert full_marks(_outcome(anchor, FULL))
    assert full_marks(_outcome(anchor, ((None, True), (True, True))))
    assert not full_marks(_outcome(anchor, SHORT))
    assert not full_marks(_outcome(anchor, ((True, False), (True, True))))
    # A member the reward model never scored has not reached full marks.
    assert not full_marks(_outcome(anchor, ((None, True), (None, None))))


def test_draws_are_task_uniforms_until_an_anchor_retires():
    refs = _refs()
    retiring = RetireFullSampler(refs, group_size=2, seed=5)
    uniform = TaskUniformSampler(refs, group_size=2, seed=5)
    for step in range(5):
        draws = retiring.sample(step, 8)
        assert _keys(draws) == _keys(uniform.sample(step, 8))
        retiring.observe(step, [_outcome(d.anchor, SHORT) for d in draws])
    assert retiring.retired == {} and retiring.streak == {}


def test_a_full_group_retires_its_anchor_for_good():
    refs = _refs()
    sampler = RetireFullSampler(refs, group_size=2, seed=1)
    sampler.observe(3, [_outcome(refs[0], FULL), _outcome(refs[1], SHORT)])
    assert sampler.retired == {refs[0].key: 3}
    assert sampler.metrics() == {
        "retired": 1.0,
        "retired_step": 1.0,
        "remaining_anchors": float(len(refs) - 1),
        "remaining_tasks": 3.0,
        "full_groups": 1.0,
    }
    for step in range(4, 40):
        assert refs[0].key not in _keys(sampler.sample(step, 8))
    sampler.observe(40, [_outcome(refs[1], SHORT)])
    assert sampler.metrics()["retired_step"] == 0.0
    assert sampler.metrics()["retired"] == 1.0


def test_patience_counts_full_groups_in_a_row():
    anchor = _refs()[0]
    sampler = RetireFullSampler(_refs(), group_size=2, seed=1, patience=3)
    sampler.observe(0, [_outcome(anchor, FULL)])
    assert sampler.streak == {anchor.key: 1} and not sampler.retired
    sampler.observe(
        1, [_outcome(anchor, FULL, index=0), _outcome(anchor, FULL, index=1)]
    )
    assert sampler.retired == {anchor.key: 1} and sampler.streak == {}

    sampler = RetireFullSampler(_refs(), group_size=2, seed=1, patience=2)
    sampler.observe(0, [_outcome(anchor, FULL)])
    sampler.observe(1, [_outcome(anchor, SHORT)])
    assert sampler.streak == {}
    sampler.observe(2, [_outcome(anchor, FULL)])
    assert sampler.streak == {anchor.key: 1} and not sampler.retired


@pytest.mark.parametrize("groups", [(FULL, SHORT), (SHORT, FULL)])
def test_one_short_group_in_a_step_resets_whatever_the_order(groups):
    anchor = _refs()[0]
    sampler = RetireFullSampler(_refs(), group_size=2, seed=1)
    sampler.observe(
        0, [_outcome(anchor, marks, index=i) for i, marks in enumerate(groups)]
    )
    assert sampler.retired == {} and sampler.streak == {}
    assert sampler.metrics()["full_groups"] == 1.0


def test_an_invalid_verdict_neither_counts_nor_resets():
    anchor = _refs()[0]
    sampler = RetireFullSampler(_refs(), group_size=2, seed=1, patience=2)
    sampler.observe(0, [_outcome(anchor, FULL)])
    sampler.observe(1, [_outcome(anchor, FULL, valid=(True, False))])
    sampler.observe(2, [_outcome(anchor, SHORT, valid=(False, True))])
    assert sampler.streak == {anchor.key: 1}
    assert sampler.metrics()["full_groups"] == 0.0
    sampler.observe(3, [_outcome(anchor, FULL)])
    assert sampler.retired == {anchor.key: 3}


def test_retired_tasks_stop_being_drawn_until_the_pool_runs_out():
    refs = _refs()
    sampler = RetireFullSampler(refs, group_size=2, seed=2)
    closing = [ref for ref in refs if ref.task == "close"]
    sampler.observe(0, [_outcome(ref, FULL, index=i) for i, ref in enumerate(closing)])
    assert sampler.metrics()["remaining_tasks"] == 2.0
    for step in range(1, 30):
        assert not any(
            key.startswith("close/") for key in _keys(sampler.sample(step, 8))
        )
    sampler.observe(30, [_outcome(ref, FULL, index=i) for i, ref in enumerate(refs)])
    assert len(sampler.retired) == len(refs)
    with pytest.raises(ContextsExhausted, match="all 9 anchors"):
        sampler.sample(31, 8)


def _run(sampler, steps, states=None):
    """Steps where ``open`` anchors score full marks and the others fall short."""
    draws = []
    for step in steps:
        drawn = sampler.sample(step, 6)
        draws.append(_keys(drawn))
        sampler.observe(
            step,
            [
                _outcome(d.anchor, FULL if d.anchor.task == "open" else SHORT, index=i)
                for i, d in enumerate(drawn)
            ],
        )
        if states is not None:
            states.append(json.loads(json.dumps(sampler.state_dict())))
    return draws


def test_a_resumed_sampler_draws_and_learns_exactly_as_the_original():
    states = []
    whole = _run(
        RetireFullSampler(_refs(), group_size=2, seed=4, patience=2), range(8), states
    )
    assert states[-1]["retired"], "some open anchor retired"
    resumed = RetireFullSampler(_refs(), group_size=2, seed=4, patience=2)
    resumed.load_state_dict(states[2])
    assert _run(resumed, range(3, 8)) == whole[3:]
    assert resumed.state_dict() == states[-1]


def test_an_empty_state_starts_with_nothing_retired_and_others_are_rejected():
    fresh = RetireFullSampler(_refs(), group_size=2, seed=4)
    fresh.load_state_dict({})
    uniform = TaskUniformSampler(_refs(), group_size=2, seed=4)
    assert _keys(fresh.sample(0, 6)) == _keys(uniform.sample(0, 6))
    # Another sampler's state; the planner checks the ordered anchors.
    with pytest.raises(ValueError, match="Not a retire_full state"):
        fresh.load_state_dict({"retired": {}, "weights": {}})
    with pytest.raises(ValueError, match="patience"):
        RetireFullSampler(_refs(), group_size=2, seed=4, patience=0)


def _sample(plan: GroupPlan, member: int, marks: tuple) -> Sample:
    return Sample(
        uid=f"{plan.group_id}-{member}",
        group=plan.group_id,
        member=member,
        task_id=plan.anchor.task_id,
        embodiment="realworld",
        steps=[
            ChunkStep(
                policy_inputs={},
                actions=torch.zeros(1),
                logprob=torch.tensor(0.0),
                value=None,
                reward=1.0,
                terminated=False,
                truncated=index == len(marks) - 1,
                policy_version=0,
            )
            for index in range(len(marks))
        ],
        metadata={"reward_info": [{FULL_MARKS: mark} for mark in marks]},
    )


def test_the_planner_feeds_rollouts_back_and_reports_retirements():
    spec = ContextSpec.from_config(
        on_defaults(
            {
                "rollout": {
                    "context": {
                        "sampler": "retire_full",
                        "sampler_args": {"patience": 1},
                    }
                }
            }
        ).rollout
    )
    assert resolve_sampler(spec).func.needs_full_marks
    planner = ContextPlanner(
        _refs(),
        source_identity={"version": 1},
        sampler=resolve_sampler(spec),
        group_size=2,
        seed=0,
    )
    plans = planner.plan(0, 4)
    groups = [[_sample(plan, m, (None, True)) for m in range(2)] for plan in plans]
    review = planner.review(0, plans, groups)
    drawn = {plan.anchor.key for plan in plans}
    assert set(planner.state_dict()["sampler"]["retired"]) == drawn
    assert review.metrics["rollout/sampler/retired"] == float(len(drawn))
    assert review.metrics["rollout/sampler/full_groups"] == 4.0
    assert review.metrics["rollout/sampler/remaining_anchors"] == float(
        len(_refs()) - len(drawn)
    )
    assert len(review.kept) == 8, "full-mark groups still train"
