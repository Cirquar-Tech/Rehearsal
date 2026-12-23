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

"""``rollout.phases``: scoring after generation gives the inline samples."""

import time
from types import SimpleNamespace

import pytest
import torch
from _fakes import rollout as fakes
from _fakes.rollout import rollout_cfg as make_cfg
from omegaconf import OmegaConf, open_dict

from rehearsal.offline_config import validate_rollout_settings
from rehearsal.ray.pool import LocalWorkers
from rehearsal.rollout.manager import RolloutManager
from rehearsal.rollout.sample import SampleEnd
from rehearsal.rollout.worker import RolloutWorker
from rehearsal.services.reward import merge_metadata_rows, metadata_rows


def _manager(cfg, models, workers=2, *, rollout_gpus=None):
    pool = LocalWorkers(
        [RolloutWorker(cfg, models=models, rank=rank) for rank in range(workers)]
    )
    manager = RolloutManager(cfg, pool, rollout_gpus=rollout_gpus)
    manager.init_workers()
    return manager, pool


def _rollouts(tmp_path, phase, models, *, recipe="grpo", steps=2):
    cfg = make_cfg(tmp_path / phase, phases=fakes.PLANS[phase], algorithm=recipe)
    if recipe != "grpo":
        cfg.algorithm.group_size = 1
    manager, pool = _manager(cfg, models)
    try:
        return [_published(manager, manager.generate(step)) for step in range(steps)]
    finally:
        manager.shutdown()


def _published(manager, result):
    """The step's samples with the policy inputs their workers publish."""
    assert all(step.policy_inputs is None for s in result.samples for step in s.steps)
    keys = [(s.uid, chunk) for s in result.samples for chunk in range(s.length)]
    (parts,) = manager.publish([keys])
    by_uid = {sample.uid: sample for sample in result.samples}
    for positions, values in parts:
        for position, value in zip(positions, values, strict=True):
            uid, chunk = keys[position]
            by_uid[uid].steps[chunk].policy_inputs = value
    return result


def _same(a, b) -> bool:
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return (
            isinstance(b, dict)
            and a.keys() == b.keys()
            and all(_same(a[k], b[k]) for k in a)
        )
    if isinstance(a, list | tuple):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def _sample_fields(sample):
    return {
        "uid": sample.uid,
        "steps": [
            {
                "policy_inputs": dict(step.policy_inputs),
                "actions": step.actions,
                "logprob": step.logprob,
                "value": step.value,
                "reward": step.reward,
                "terminated": step.terminated,
                "truncated": step.truncated,
            }
            for step in sample.steps
        ],
        "bootstrap": sample.bootstrap_value,
        "metadata": sample.metadata,
    }


@pytest.mark.parametrize(
    ("models", "recipe"),
    [
        # The reward model terminates some branches (sparse success).
        ("_fakes.rollout:build_models", "grpo"),
        ("_fakes.rollout:build_models", "gae"),
        ("_fakes.rollout:build_models", "sequence_advantage"),
        # A window travels in the next context; never terminates (rubric).
        ("_fakes.rollout:build_window_models", "grpo"),
        # The world model terminates too, earlier than the reward for some.
        ("_fakes.rollout:build_terminating_models", "gae"),
    ],
)
def test_after_generation_gives_the_inline_samples(tmp_path, models, recipe):
    inline = _rollouts(tmp_path, "inline", models, recipe=recipe)
    after = _rollouts(tmp_path, "after_generation", models, recipe=recipe)
    ends = set()
    for one, other in zip(inline, after, strict=True):
        assert len(one.samples) == len(other.samples) > 0
        # Inline scoring knows the actual terminals when it requests values.
        # Deferred scoring may discard some of the bootstraps after scoring.
        requested = (
            sum(s.end != SampleEnd.TERMINATED for s in one.samples)
            if recipe == "gae"
            else 0
        )
        key = "perf/rollout/policy/value_items"
        assert one.metrics.get(key, 0) == requested
        if recipe != "gae":
            assert key not in other.metrics
        for a, b in zip(one.samples, other.samples, strict=True):
            assert _same(_sample_fields(a), _sample_fields(b)), a.uid
            assert (a.bootstrap_value is not None) == (
                recipe == "gae" and a.end != SampleEnd.TERMINATED
            )
            ends.add(a.end)
        assert [o.scores for o in one.outcomes] == [o.scores for o in other.outcomes]
    if "window" in models:
        assert SampleEnd.TERMINATED not in ends
    else:
        assert SampleEnd.TERMINATED in ends


@pytest.mark.parametrize("phase,elapsed", [("inline", 10), ("after_generation", 15)])
def test_global_throughput_includes_all_phases(tmp_path, monkeypatch, phase, elapsed):
    cfg = make_cfg(tmp_path, groups_per_step=10, phases=fakes.PLANS[phase])
    manager, pool = _manager(cfg, "_fakes.rollout:build_models", rollout_gpus=4)
    clock = 0
    each = pool.each

    def advance(method, calls, **kwargs):
        nonlocal clock
        results = each(method, calls, **kwargs)
        if method == "generate":
            clock += 10
        elif method == "run_phase":
            clock += 5
        return results

    monkeypatch.setattr(pool, "each", advance)
    monkeypatch.setattr(
        "rehearsal.rollout.manager.time",
        SimpleNamespace(perf_counter=lambda: clock, monotonic=time.monotonic),
    )
    try:
        result = manager.generate(0)
    finally:
        manager.shutdown()
    metrics = result.metrics
    assert metrics["perf/rollout_time"] == elapsed
    assert metrics["perf/rollout/generation/run_time"] == 10
    assert metrics["perf/rollout/branches_per_sec"] == 20 / elapsed
    assert metrics["perf/rollout/branches_per_gpu_sec"] == 20 / elapsed / 4
    chunks = sum(sample.length for sample in result.samples)
    assert metrics["perf/rollout/chunks_per_sec"] == chunks / elapsed


def test_after_generation_generates_past_a_reward_terminal_then_cuts(tmp_path):
    inline = _rollouts(tmp_path, "inline", "_fakes.rollout:build_models", steps=1)
    after = _rollouts(
        tmp_path, "after_generation", "_fakes.rollout:build_models", steps=1
    )
    # Waiting chunks include those past a reward terminal; samples do not.
    waiting = after[0].metrics["rollout/waiting_chunks"]
    assert waiting > inline[0].metrics["rollout/chunks"]
    assert after[0].metrics["rollout/chunks"] == inline[0].metrics["rollout/chunks"]
    for phase in ("generation", "reward"):
        for action in ("wake", "run", "sleep"):
            assert f"perf/rollout/{phase}/{action}_time" in after[0].metrics
    # Each service reports from the phase that used it: the scoring phase
    # does not overwrite the requests made while generating.
    assert after[0].metrics["perf/rollout/reward_request/items"] == waiting
    assert after[0].metrics["perf/rollout/reward/items"] == waiting
    # One phase: nothing sleeps after generating, and no phase follows.
    assert "perf/rollout/generation/run_time" in inline[0].metrics
    assert "perf/rollout/generation/sleep_time" not in inline[0].metrics
    assert "perf/rollout/reward/run_time" not in inline[0].metrics


def _logged(tmp_path, phase, **extra):
    cfg = make_cfg(tmp_path / phase, phases=fakes.PLANS[phase])
    with open_dict(cfg):
        cfg.update(extra)
    fakes.EVENTS.clear()
    return _manager(cfg, "_fakes.rollout:build_logged_models", workers=1)


def test_each_phase_wakes_only_its_models(tmp_path):
    manager, pool = _logged(tmp_path, "after_generation")
    try:
        manager.generate(0)
    finally:
        manager.shutdown()
    events = [e for e in fakes.EVENTS if e != "world_model.rollout"]
    rollouts = [i for i, e in enumerate(fakes.EVENTS) if e == "world_model.rollout"]
    assert events == [
        "world_model.reload",  # generation: wake
        "world_model.offload",  # generation: sleep
        "reward.reload",  # reward: wake
        *["reward.score"] * events.count("reward.score"),  # reward: run
        "reward.offload",  # reward: sleep
    ]
    # Nothing was scored while the world model generated.
    assert fakes.EVENTS.index("reward.score") > rollouts[-1]

    manager, pool = _logged(tmp_path, "inline")
    try:
        manager.generate(0)
    finally:
        manager.shutdown()
    assert fakes.EVENTS[:2] == ["world_model.reload", "reward.reload"]
    assert "world_model.offload" not in fakes.EVENTS


def test_a_failed_scoring_ends_the_step(tmp_path):
    manager, pool = _logged(tmp_path, "after_generation", fake_reward_fails=True)
    try:
        with pytest.raises(RuntimeError, match="reward server failed"):
            manager.generate(0)
        # The worker dropped the step; the next one starts clean.
        assert pool.workers[0]._generated is None
        assert not pool.workers[0].env.pending
    finally:
        manager.shutdown()
    assert "reward.offload" not in fakes.EVENTS


@pytest.mark.parametrize(
    "phases",
    [
        [["policy", "world_model"]],  # no reward model
        [["policy"], ["world_model", "reward"]],  # generation needs the world model
        [["policy", "world_model", "reward"], ["reward"]],  # twice
        [["policy", "world_model", "reward", "critic"]],  # unknown
    ],
)
def test_the_phase_plan_is_checked(tmp_path, phases):
    with pytest.raises(ValueError, match="rollout.phases"):
        validate_rollout_settings(make_cfg(tmp_path, phases=phases))


def test_request_metadata_rows_split_and_merge():
    metadata = {"windows": [None, [1.0, 2.0], None], "ids": torch.arange(3)}
    rows = metadata_rows(metadata, 3)
    assert rows[1] == {"windows": [[1.0, 2.0]], "ids": torch.tensor([1])}
    merged = merge_metadata_rows([rows[2], rows[0], rows[1]])
    assert merged["windows"] == [None, None, [1.0, 2.0]]
    assert torch.equal(merged["ids"], torch.tensor([2, 0, 1]))
    # Batch-level values cannot be scored in other batches.
    with pytest.raises(TypeError, match="one entry per branch"):
        metadata_rows({"model": "rm"}, 3)
    with pytest.raises(TypeError, match="one entry per branch"):
        metadata_rows({"windows": [None]}, 3)


def test_the_base_config_scores_inline(repo_root):
    base = OmegaConf.load(repo_root / "configs" / "base.yaml")
    assert base.rollout.phases == fakes.PLANS["inline"]


def test_each_phase_end_is_logged(tmp_path):
    lines = []
    cfg = make_cfg(tmp_path, phases=fakes.PLANS["after_generation"])
    pool = LocalWorkers([RolloutWorker(cfg, models="_fakes.rollout:build_models")])
    manager = RolloutManager(cfg, pool, log=lines.append)
    manager.init_workers()
    try:
        manager.generate(0)
    finally:
        manager.shutdown()
    assert [line.split(":")[0] for line in lines] == [
        f"rollout phase {phase} {action}"
        for phase in ("generation", "reward")
        for action in ("wake", "run", "sleep")
    ]
    assert all(line.endswith("s") for line in lines)


def test_invalid_verdicts_mark_the_same_branches_in_both_plans(tmp_path):
    models = "_fakes.rollout:build_invalid_window_models"
    inline = _rollouts(tmp_path, "inline", models)
    after = _rollouts(tmp_path, "after_generation", models)
    flags = []
    for one, other in zip(inline, after, strict=True):
        valid = [sample.reward_valid for sample in one.samples]
        assert valid == [sample.reward_valid for sample in other.samples]
        flags += valid
        for result in (one, other):
            assert result.metrics["rollout/invalid_reward_fraction"] == pytest.approx(
                valid.count(False) / len(valid)
            )
            scores = [s.score for s in result.samples if s.reward_valid]
            assert result.metrics["rollout/score_mean"] == pytest.approx(
                sum(scores) / len(scores)
            )
        assert [o.reward_valid for o in one.outcomes] == [
            o.reward_valid for o in other.outcomes
        ]
    assert True in flags and False in flags
