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

import random

import pytest
import torch
from _fakes.recipe import on_defaults
from omegaconf import OmegaConf

from rehearsal.core.world_model_io import WorldModelContext
from rehearsal.data.anchors import AnchorRef, TaskAnchorSampler, checked_anchor_refs
from rehearsal.rollout.contexts import (
    ContextSampler,
    ContextsExhausted,
    ContextSpec,
    Draw,
    EmbodimentContextSource,
    GroupPlan,
    Verdict,
    resolve_anchor_filters,
    resolve_group_filters,
    resolve_sampler,
)
from rehearsal.rollout.planner import ContextPlanner, member_seed
from rehearsal.rollout.sample import ChunkStep, Sample, SampleEnd
from rehearsal.rollout.samplers import TaskUniformSampler

TASK_SIZES = {"open": 5, "close": 3, "stack": 7}


def _refs(sizes=TASK_SIZES) -> list[AnchorRef]:
    refs = []
    for task_id, (task, count) in enumerate(sizes.items()):
        for frame in range(count):
            refs.append(
                AnchorRef(
                    key=f"{task}/0@{frame}",
                    task=task,
                    task_id=task_id,
                    index=len(refs),
                    attrs={"frame": frame, "success": frame % 2 == 0},
                )
            )
    return refs


class OldDataset:
    """The previous datasets' sampling surface over the same anchors."""

    def __init__(self, refs):
        self.refs = refs
        self.tasks = tuple(dict.fromkeys(ref.task for ref in refs))
        counts = [sum(ref.task == task for ref in refs) for task in self.tasks]
        self._sampler = TaskAnchorSampler(self.tasks, counts)

    def sample_index(self, rng):
        return self._sampler.sample(rng)

    def __getitem__(self, index):
        ref = self.refs[index]
        return WorldModelContext(
            metadata={
                "task": ref.task,
                "episode_id": 0,
                "offline_anchor_frame": ref.attrs["frame"],
                "index": index,
            }
        )


def test_task_uniform_refills_draw_new_groups_deterministically():
    def calls(sampler):
        return [[draw.anchor.key for draw in sampler.sample(3, 8)] for _ in range(3)]

    first = calls(TaskUniformSampler(_refs(), group_size=2, seed=7))
    again = calls(TaskUniformSampler(_refs(), group_size=2, seed=7))
    assert first == again
    assert first[0] != first[1] != first[2]


def test_anchor_keys_must_be_unique():
    refs = _refs()
    duplicate = AnchorRef(key=refs[0].key, task="open", task_id=0, index=len(refs))
    with pytest.raises(ValueError, match="unique"):
        checked_anchor_refs([*refs, duplicate])


class RetireSaturated(ContextSampler):
    """Test-only feedback sampler: never draws an anchor again once a whole
    group from it scored full marks."""

    def __init__(self, anchors, *, group_size, seed, full=1.0):
        super().__init__(anchors, group_size=group_size, seed=seed)
        self.full = full
        self.retired: set[str] = set()

    def sample(self, step, num_groups):
        live = [anchor for anchor in self.anchors if anchor.key not in self.retired]
        if not live:
            raise ContextsExhausted
        rng = random.Random(f"{self.seed}:{step}")
        return [
            Draw(rng.choice(live), tags={"live": len(live)}) for _ in range(num_groups)
        ]

    def observe(self, step, outcomes):
        for outcome in outcomes:
            if all(score >= self.full for score in outcome.scores):
                self.retired.add(outcome.plan.anchor.key)

    def state_dict(self):
        return {"retired": sorted(self.retired)}

    def load_state_dict(self, state):
        self.retired = set(state["retired"])

    def metrics(self):
        return {"retired": len(self.retired)}


def _sample(plan: GroupPlan, member: int, reward: float) -> Sample:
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
                reward=reward,
                terminated=True,
                truncated=False,
                policy_version=0,
            )
        ],
        metadata={"reward_info": [{"window": member}]},
    )


def _rollout(plans, score):
    """Fake rollout: every member of a group scores ``score(anchor)``."""
    return [
        [_sample(plan, member, score(plan.anchor)) for member in range(plan.size)]
        for plan in plans
    ]


def _planner(**kwargs) -> ContextPlanner:
    kwargs.setdefault("sampler", RetireSaturated)
    return ContextPlanner(
        _refs(), source_identity={"version": 1}, group_size=2, seed=11, **kwargs
    )


def test_plans_carry_ids_seeds_and_tags():
    planner = _planner()
    first = planner.plan(4, 3)
    refill = planner.plan(4, 2)
    assert [plan.group_id for plan in first + refill] == [(4, i) for i in range(5)]
    assert first[0].seeds == (
        member_seed(11, (4, 0), 0),
        member_seed(11, (4, 0), 1),
    )
    assert first[0].seeds[0] != first[0].seeds[1]
    assert first[0].tags == {"live": len(_refs())}
    assert planner.plan(5, 1)[0].group_id == (5, 0)


def test_feedback_retires_saturated_anchors_and_survives_a_resume():
    def score(anchor):
        return 1.0 if anchor.task == "close" else 0.5

    planner = _planner()
    states = []
    for step in range(6):
        plans = planner.plan(step, 4)
        review = planner.review(step, plans, _rollout(plans, score))
        states.append(planner.state_dict())
        retired = planner.sampler.retired
        assert review.metrics["rollout/sampler/retired"] == len(retired)
        assert all(key.startswith("close/") for key in retired)
    assert retired, "some saturated anchor was drawn and retired"

    resumed = _planner()
    resumed.load_state_dict(states[2])
    reference = _planner()
    reference.load_state_dict(states[2])
    for step in (3, 4, 5):
        plans = resumed.plan(step, 4)
        assert [p.anchor.key for p in plans] == [
            p.anchor.key for p in reference.plan(step, 4)
        ]
        resumed.review(step, plans, _rollout(plans, score))
        reference.review(step, plans, _rollout(plans, score))
    assert resumed.state_dict() == states[5]


def test_exhausted_contexts_reach_the_caller():
    planner = _planner()
    for step in range(200):
        try:
            plans = planner.plan(step, 4)
        except ContextsExhausted:
            break
        planner.review(step, plans, _rollout(plans, lambda anchor: 1.0))
    else:
        pytest.fail("every anchor scored full marks, so the sampler must run out")
    assert len(planner.sampler.retired) == len(_refs())


def test_group_filters_drop_groups_but_the_sampler_sees_them_all():
    observed = []

    class Recording(RetireSaturated):
        def observe(self, step, outcomes):
            observed.extend(outcomes)

    def same_scores(outcome):
        if len(set(outcome.scores)) == 1:
            return Verdict(keep=False, reason="zero_std")
        return Verdict(keep=True)

    planner = _planner(sampler=Recording, group_filters=[same_scores])
    plans = planner.plan(0, 4)
    groups = _rollout(plans, lambda anchor: 0.5)
    groups[1][1].steps[0].reward = 0.25
    review = planner.review(0, plans, groups)
    assert review.kept == groups[1]
    assert [outcome.dropped for outcome in observed] == [
        "zero_std",
        None,
        "zero_std",
        "zero_std",
    ]
    assert review.metrics["rollout/groups"] == 4.0
    assert review.metrics["rollout/filter/drop_zero_std"] == 3.0
    assert observed[1].scores == (0.5, 0.25)
    assert observed[1].reward_info == (({"window": 0},), ({"window": 1},))
    assert observed[1].ends == (SampleEnd.TERMINATED, SampleEnd.TERMINATED)


def only_task(anchors, *, task):
    return [anchor for anchor in anchors if anchor.task == task]


def failures(anchors):
    return [anchor for anchor in anchors if not anchor.attrs["success"]]


def test_filters_narrow_the_anchors_and_the_identity():
    planner = _planner(filters=[lambda anchors: only_task(anchors, task="stack")])
    assert {anchor.task for anchor in planner.anchors} == {"stack"}
    assert all(p.anchor.task == "stack" for p in planner.plan(0, 8))
    assert planner.summary()["source_anchors"] == len(_refs())
    with pytest.raises(ValueError, match="other anchors"):
        planner.load_state_dict(_planner().state_dict())


def test_resume_requires_the_same_ordered_anchors_and_source():
    planner = _planner()
    state = planner.state_dict()
    with pytest.raises(ValueError, match="other anchors"):
        planner.load_state_dict({"sampler": state["sampler"]})
    reordered = _planner(filters=[lambda refs: list(reversed(refs))])
    with pytest.raises(ValueError, match="other anchors"):
        reordered.load_state_dict(state)
    state["selection"]["source"] = {"version": 2}
    with pytest.raises(ValueError, match="sampling settings"):
        planner.load_state_dict(state)


def test_filters_must_leave_an_anchor():
    with pytest.raises(ValueError, match="no anchor"):
        _planner(filters=[lambda anchors: []])


def test_spec_defaults_and_plugins_by_import_path():
    assert ContextSpec.from_config(on_defaults({}).rollout) == ContextSpec()
    spec = ContextSpec.from_config(
        on_defaults(
            {
                "rollout": {
                    "context": {
                        "filters": [
                            f"{__name__}:failures",
                            {"name": f"{__name__}:only_task", "args": {"task": "open"}},
                        ],
                        "sampler": f"{__name__}:RetireSaturated",
                        "sampler_args": {"full": 0.9},
                    },
                    "group_filters": [f"{__name__}:failures"],
                }
            }
        ).rollout
    )
    filters = resolve_anchor_filters(spec)
    refs = _refs()
    narrowed = filters[1](filters[0](refs))
    assert {(a.task, a.attrs["success"]) for a in narrowed} == {("open", False)}
    assert resolve_group_filters(spec) == [failures]
    sampler = resolve_sampler(spec)(refs, group_size=1, seed=0)
    assert isinstance(sampler, RetireSaturated) and sampler.full == 0.9
    assert isinstance(
        resolve_sampler(ContextSpec())(refs, group_size=1, seed=0), TaskUniformSampler
    )


def test_spec_rejects_unknown_keys_and_names():
    with pytest.raises(ValueError, match="Unknown rollout.context keys"):
        ContextSpec.from_config({"context": {"sampler_arg": {}}})
    with pytest.raises(ValueError, match="Unknown anchor filter"):
        resolve_anchor_filters(ContextSpec(filters=("retire_saturated",)))
    with pytest.raises(ValueError, match="entry"):
        resolve_group_filters(ContextSpec(group_filters=({"path": "x:y"},)))


def test_embodiment_source_builds_only_its_own_anchors(monkeypatch):
    refs = _refs()

    class Dataset(OldDataset):
        identity = {"dataset": "abc"}
        closed = False

        def anchor_refs(self):
            return refs

        def close(self):
            self.closed = True

    class Embodiment:
        def build_context_dataset(self, data, *, context_length, rollout_steps):
            assert (context_length, rollout_steps) == (5, 40)
            return Dataset(refs)

    monkeypatch.setattr(
        "rehearsal.embodiments.embodiment_for_cfg", lambda cfg: Embodiment()
    )
    cfg = OmegaConf.create(
        {
            "env": {"train": {"env_type": "x", "max_steps_per_rollout_epoch": 40}},
            "reset_sampler": {"context_length": 5},
            "offline_data": {},
        }
    )
    source = EmbodimentContextSource(cfg)
    assert source.anchors() == tuple(refs) and source.identity() == {"dataset": "abc"}
    assert source.build(refs[3]).metadata["index"] == 3
    moved = AnchorRef(key=refs[3].key, task="open", task_id=0, index=4)
    with pytest.raises(KeyError, match="not in this dataset"):
        source.build(moved)
    source.close()
    assert source.dataset.closed
