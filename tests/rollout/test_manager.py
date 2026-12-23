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

"""Rollout workers and the manager in one process, on fake models."""

import json

import pytest
import torch
from _fakes import rollout
from _fakes.rollout import PLANS, STATES, P
from _fakes.rollout import rollout_cfg as make_cfg

from rehearsal.core.world_model_io import EMBODIMENT, WorldModelContext
from rehearsal.offline_config import validate_rollout_settings
from rehearsal.ray.pool import LocalWorkers
from rehearsal.rollout.contexts import ContextsExhausted, Verdict
from rehearsal.rollout.manager import (
    RolloutManager,
    _combine,
    groups_per_step,
    split_evenly,
)
from rehearsal.rollout.sample import SampleEnd
from rehearsal.rollout.storage import load_step
from rehearsal.rollout.worker import RolloutWorker, rollout_options
from rehearsal.rollout.world_model_worker import WorldModelWorker
from rehearsal.serving.client import InferenceError
from rehearsal.serving.wm_router import RouterClient
from rehearsal.training.loop import SavedRollouts
from rehearsal.utils.seeding import derive_seed

MODELS = "_fakes.rollout:build_models"


def make_manager(cfg, workers=2):
    pool = LocalWorkers(
        [RolloutWorker(cfg, models=MODELS, rank=rank) for rank in range(workers)]
    )
    manager = RolloutManager(cfg, pool)
    manager.init_workers()
    return manager, pool


def drop_same_scores(outcome):
    if len(set(outcome.scores)) == 1:
        return Verdict(keep=False, reason="same_scores")
    return Verdict(keep=True)


def test_reward_means_follow_scored_chunks_across_workers():
    metrics = _combine(
        [
            {
                "perf/rollout/reward/items": 1,
                "rollout/reward/chunk_success_rate": 1.0,
                "rollout/reward/scored_frame_count": 20,
            },
            {
                "perf/rollout/reward/items": 9,
                "rollout/reward/chunk_success_rate": 0.0,
                "rollout/reward/scored_frame_count": 180,
            },
            {},  # No scoring work on this worker.
        ]
    )
    assert metrics["rollout/reward/chunk_success_rate"] == pytest.approx(0.1)
    assert metrics["rollout/reward/scored_frame_count"] == 200
    assert metrics["perf/rollout/reward/items"] == 10


def test_a_step_runs_on_every_worker_and_is_saved(tmp_path):
    cfg = make_cfg(tmp_path, save={"dir": str(tmp_path / "rollouts"), "videos": 3})
    manager, pool = make_manager(cfg)
    try:
        assert groups_per_step(cfg) == 4
        worker = pool.workers[0]
        env = worker.env
        robot = env.for_context(WorldModelContext(metadata={EMBODIMENT: "realworld"}))
        assert robot is env.embodiments["realworld"]
        assert robot.options is worker.options.embodiments["realworld"]
        assert robot.options.max_chunks == 3
        assert robot.options.max_episode_steps == 0
        step = manager.generate(0)
    finally:
        manager.shutdown()

    # Four groups of two, split two and two over the workers, in plan order.
    assert [s.group for s in step.samples] == [(0, g) for g in range(4) for _ in "ab"]
    assert [s.member for s in step.samples] == [0, 1] * 4
    assert step.metrics["rollout/branches"] == 8.0
    assert step.metrics["rollout/groups"] == 4.0
    assert step.metrics["perf/rollout/policy/items"] > 0
    assert step.metrics["perf/rollout/reward/items"] > 0
    ends = sum(v for k, v in step.metrics.items() if k.startswith("rollout/end_"))
    assert ends == pytest.approx(1.0)
    assert "rollout/same_score_groups" in step.metrics
    # The fake models end branches every way; members of a group agree.
    assert {s.end for s in step.samples} <= set(SampleEnd)
    for first, second in zip(step.samples[::2], step.samples[1::2], strict=True):
        assert first.score == second.score
    # What the workers saved is what came back.
    saved = load_step(tmp_path / "rollouts", 0)
    assert all(s.embodiment == "realworld" for s in saved)
    assert all(s.metadata["anchor"].startswith("realworld/") for s in saved)
    assert step.metrics["rollout/realworld/branches"] == 8.0
    assert [s.uid for s in saved] == [s.uid for s in step.samples]
    assert [s.score for s in saved] == [s.score for s in step.samples]
    root = tmp_path / "rollouts/step_000000"
    for rank in (0, 1):
        assert (root / f"rank_{rank:03d}/branches.mp4").stat().st_size > 0
    groups = json.loads((root / "groups.json").read_text())
    assert [g["group_id"] for g in groups] == [[0, g] for g in range(4)]
    assert all(g["dropped"] is None for g in groups)
    assert all(g["embodiment"] == "realworld" for g in groups)
    assert all(worker.env is None for worker in pool.workers)


def test_rollout_publishes_only_after_review_and_retries_in_a_new_directory(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    cfg = make_cfg(
        tmp_path,
        phases=PLANS["after_generation"],
        groups_per_step=1,
        save={"dir": "rollouts"},
    )
    root = tmp_path / "rollouts"
    target = root / "step_000000"
    manager, _ = make_manager(cfg)

    def interrupt(*args):
        assert not target.exists()
        raise RuntimeError("interrupted review")

    try:
        monkeypatch.setattr(manager.planner, "review", interrupt)
        with pytest.raises(RuntimeError, match="interrupted review"):
            manager.generate(0)
    finally:
        manager.shutdown()
    (staging,) = root.iterdir()
    assert (staging / "rank_001/samples.json").is_file()
    with pytest.raises(ValueError, match="incomplete"):
        SavedRollouts(root, embodiments=("realworld",)).generate(0)

    manager, _ = make_manager(cfg)
    try:
        step = manager.generate(0)
        with pytest.raises(FileExistsError, match="rollout.save.dir"):
            manager.generate(0)
    finally:
        manager.shutdown()
    assert staging.exists()
    manifest = json.loads((target / "_COMMITTED.json").read_text())
    assert manifest["ranks"] == [
        {"rank": 0, "groups": 0, "samples": 0},
        {"rank": 1, "groups": 1, "samples": 2},
    ]
    replay = SavedRollouts(root, embodiments=("realworld",)).generate(0)
    assert replay.holders == step.holders
    assert [s.score for s in replay.samples] == [s.score for s in step.samples]
    assert all(c.policy_inputs is not None for s in replay.samples for c in s.steps)


def test_manager_refuses_to_publish_an_incomplete_rank(tmp_path, monkeypatch):
    root = tmp_path / "rollouts"
    cfg = make_cfg(tmp_path, save={"dir": str(root)})
    manager, _ = make_manager(cfg)
    monkeypatch.setattr("rehearsal.rollout.worker.save_samples", lambda *a, **kw: None)
    try:
        with pytest.raises(ValueError, match="ranks"):
            manager.generate(0)
    finally:
        manager.shutdown()
    assert not (root / "step_000000").exists()


def test_group_filters_and_resume_state_reach_the_planner(tmp_path):
    cfg = make_cfg(tmp_path, group_filters=[f"{__name__}:drop_same_scores"])
    manager, _ = make_manager(cfg, workers=1)
    try:
        step = manager.generate(5)
        state = manager.state_dict()
    finally:
        manager.shutdown()
    # The fake policy is deterministic, so every group scores alike.
    assert step.samples == []
    assert step.metrics["rollout/filter/drop_same_scores"] == 4.0
    assert (
        step.metrics["perf/rollout/branches_per_sec"]
        == 8 / step.metrics["perf/rollout_time"]
    )
    assert {o.dropped for o in step.outcomes} == {"same_scores"}
    assert [o.plan.group_id for o in step.outcomes] == [(5, g) for g in range(4)]
    other = RolloutManager(cfg, LocalWorkers([]))
    other.load_state_dict(state)
    changed = make_cfg(tmp_path)
    changed.embodiments.realworld.rollout.context.source_args.anchors = 5
    with pytest.raises(ValueError, match="other anchors"):
        RolloutManager(changed, LocalWorkers([])).load_state_dict(state)


def test_workers_must_read_the_managers_anchors(tmp_path):
    cfg = make_cfg(tmp_path)
    other = make_cfg(tmp_path)
    other.embodiments.realworld.rollout.context.source_args.anchors = len(STATES) + 1
    pool = LocalWorkers([RolloutWorker(other, models=MODELS, rank=0)])
    manager = RolloutManager(cfg, pool)
    try:
        with pytest.raises(RuntimeError, match="reads other data"):
            manager.init_workers()
    finally:
        manager.shutdown()


def test_an_exhausted_sampler_reaches_the_driver(tmp_path):
    cfg = make_cfg(tmp_path)
    manager, _ = make_manager(cfg, workers=1)

    def exhausted(step, num_groups):
        raise ContextsExhausted

    manager.planner.sampler.sample = exhausted
    try:
        with pytest.raises(ContextsExhausted):
            manager.generate(0)
    finally:
        manager.shutdown()


def test_a_world_model_that_starts_asleep_is_woken_for_the_first_rollout(tmp_path):
    cfg = make_cfg(tmp_path)
    worker = RolloutWorker(cfg, models="_fakes.rollout:build_asleep_models", rank=0)
    manager = RolloutManager(cfg, LocalWorkers([worker]))
    manager.init_workers()
    try:
        manager.generate(0)
        assert manager.world_models.workers[0].model.residency == ["reload"]
        manager.sleep()
        manager.sleep()
        assert manager.world_models.workers[0].model.residency == ["reload", "offload"]
        manager.generate(1)
        assert manager.world_models.workers[0].model.residency == [
            "reload",
            "offload",
            "reload",
        ]
    finally:
        manager.shutdown()


def test_sleep_releases_and_each_step_wakes_the_models(tmp_path):
    cfg = make_cfg(tmp_path)
    worker = RolloutWorker(cfg, models=MODELS, rank=0)
    manager = RolloutManager(cfg, LocalWorkers([worker]))
    manager.init_workers()
    try:
        manager.sleep()
        assert manager.world_models.workers[0].model.residency == ["offload"]
        assert worker.models.reward.residency == ["offload"]
        worker.set_policy_version(4)
        result = manager.generate(0)
        assert manager.world_models.workers[0].model.residency == ["offload", "reload"]
        assert worker.models.reward.residency == ["offload", "reload"]
        assert {step.policy_version for s in result.samples for step in s.steps} == {4}
    finally:
        manager.shutdown()
        worker.shutdown()
    assert worker.models.reward.closed and worker.source.sources["realworld"].closed


def test_rollout_options_defaults_and_overrides(tmp_path):
    cfg = make_cfg(tmp_path)
    options = rollout_options(cfg)
    assert options.function == "imagined"
    assert list(options.embodiments) == ["realworld"]
    assert options.embodiments["realworld"].max_chunks == 3
    assert not options.use_sampling_seed
    assert not options.bootstrap and options.save_dir is None
    assert "max_concurrency" not in cfg.rollout.services.policy
    cfg.algorithm.bootstrap = True
    assert rollout_options(cfg).bootstrap


@pytest.mark.parametrize(
    "service,key,value",
    [
        ("policy", "max_batch", 0),
        ("reward", "max_concurrency", 0),
        ("world_model", "max_delay_ms", -1),
    ],
)
def test_service_limits_are_checked_before_launch(tmp_path, service, key, value):
    cfg = make_cfg(tmp_path, services={service: {key: value}})
    with pytest.raises(ValueError, match=f"rollout.services.{service}"):
        validate_rollout_settings(cfg)


def test_worker_seed_and_per_chunk_action_seeds(tmp_path, monkeypatch):
    class Policy(rollout.FakePolicy):
        def __init__(self):
            super().__init__()
            self.engine_seed = torch.initial_seed()

        def predict_action_batch(self, env_obs, mode, *, sampling_seeds):
            actions, result = super().predict_action_batch(env_obs, mode)
            # A test-only trace of exactly what reached this branch on each call.
            result["forward_inputs"]["trace"] = torch.tensor(sampling_seeds)
            return actions, result

    monkeypatch.setattr(rollout, "FakePolicy", Policy)
    root = tmp_path / "samples"
    cfg = make_cfg(tmp_path, use_sampling_seed=True, save={"dir": str(root)})
    cfg.seed = 73
    before = torch.get_rng_state()
    manager, pool = make_manager(cfg)
    try:
        assert [w.models.policy.engine_seed for w in pool.workers] == [73, 74]
        assert torch.equal(before, torch.get_rng_state())
        manager.generate(0)
    finally:
        manager.shutdown()

    samples = load_step(root, 0)
    assert max(s.length for s in samples) >= 2
    for sample in samples:
        assert [step.policy_inputs["trace"].item() for step in sample.steps] == [
            derive_seed("action", sample.metadata["seed"], chunk)
            for chunk in range(sample.length)
        ]


def test_split_evenly_keeps_order_and_balance():
    parts = split_evenly(list(range(7)), 3)
    assert parts == [[0, 1], [2, 3], [4, 5, 6]]
    assert split_evenly([1], 2) == [[], [1]]


@pytest.mark.parametrize("policies, replicas", [(2, 1), (1, 3), (2, 2)])
def test_independent_world_model_pool(tmp_path, policies, replicas):
    cfg = make_cfg(tmp_path, phases=[["policy", "world_model"], ["reward"]])
    policy = LocalWorkers(
        [RolloutWorker(cfg, models=MODELS, rank=i) for i in range(policies)]
    )
    wm = LocalWorkers(
        [WorldModelWorker(cfg, models=MODELS, rank=i) for i in range(replicas)]
    )
    manager = RolloutManager(cfg, policy, world_models=wm)
    manager.init_workers()
    try:
        assert manager.routes == [list(range(replicas))] * policies
        result = manager.generate(0)
        count = sum(s.length for s in result.samples)
        assert result.metrics["perf/rollout/world_model/items"] >= count
        for key in ("requests", "branches"):
            assert (
                result.metrics[f"perf/rollout/wm_router/{key}"]
                == result.metrics[f"perf/rollout/wm_http/{key}"]
            )
        for key in ("reserve_time", "claim_time", "admission_time", "finish_time"):
            assert result.metrics[f"perf/rollout/wm_router/{key}"] >= 0
        assert all(worker.model.seen for worker in wm.workers)
        assert set(result.holders.values()) == set(range(policies))
        assert all(w.model.residency == ["reload", "offload"] for w in wm.workers)
        manager.sleep()
        assert all(w.model.residency == ["reload", "offload"] for w in wm.workers)
        keys = [(s.uid, i) for s in result.samples for i in range(s.length)]
        (published,) = manager.publish([keys])
        assert sorted(i for positions, _ in published for i in positions) == list(
            range(count)
        )
    finally:
        manager.shutdown()


def test_two_chunks_can_switch_engines_on_a_restricted_route(tmp_path):
    cfg = make_cfg(tmp_path, groups_per_step=1)
    member = cfg.embodiments.realworld
    member.rollout.context.source_args.anchors = 1
    member.env.train.max_imagined_chunks_per_episode = 2
    cfg.algorithm.group_size = 1
    policy = LocalWorkers([RolloutWorker(cfg, models=MODELS, rank=0)])
    wm = LocalWorkers([WorldModelWorker(cfg, models=MODELS, rank=i) for i in range(3)])
    manager = RolloutManager(cfg, policy, world_models=wm, routes=[[2, 1]])
    manager.init_workers()
    try:
        (sample,) = manager.generate(0).samples
        # A policy's endpoint order need not match the global engine IDs.
        assert not wm.workers[0].model.seen
        seen = sorted(worker.model.seen for worker in wm.workers[1:])
        assert seen == [[(0, 0, 0)], [(0, 1, P)]]
    finally:
        manager.shutdown()

    reference, _ = make_manager(cfg, workers=1)
    try:
        (expected,) = reference.generate(0).samples
        assert sample.uid == expected.uid
        assert sample.metadata["seed"] == expected.metadata["seed"]
        assert sample.score == expected.score
    finally:
        reference.shutdown()


def test_resident_engines_accept_new_work_only_during_generation(tmp_path, monkeypatch):
    manager, pool = make_manager(make_cfg(tmp_path), workers=1)
    (policy,) = pool.workers
    client = RouterClient(manager.router.endpoint, timeout=3)
    run = policy.loop.run_until_complete

    def probe(*args, **kwargs):
        pytest.fail("Manager already confirmed readiness at wake")

    monkeypatch.setattr("rehearsal.serving.client.InferenceClient.health", probe)
    try:
        for step in (0, 1):
            with pytest.raises(InferenceError, match="closed"):
                run(client.reserve("outside", 0, "realworld", 1, 10, 30))
            result = manager.generate(step)
            assert (
                result.metrics["perf/rollout/wm_router/branches"]
                == result.metrics["perf/rollout/wm_http/branches"]
            )
        assert manager.world_models.workers[0].model.residency == ["reload"]
    finally:
        run(client.close())
        manager.shutdown()


def test_generation_failure_revokes_only_unclaimed_work(tmp_path, monkeypatch):
    manager, pool = make_manager(make_cfg(tmp_path), workers=1)
    (policy,) = pool.workers
    client = RouterClient(manager.router.endpoint, timeout=3)
    run = policy.loop.run_until_complete

    def fail(*args):
        assert run(client.reserve("running", 0, "realworld", 1, 10, 30)) == 0
        run(client.claim("running", 0))
        assert run(client.reserve("unsent", 0, "realworld", 1, 10, 30)) == 0
        raise RuntimeError("interrupted generation")

    try:
        monkeypatch.setattr(policy, "generate", fail)
        with pytest.raises(RuntimeError, match="interrupted generation"):
            manager.generate(0)
        with pytest.raises(InferenceError, match="claim"):
            run(client.claim("unsent", 0))
        with pytest.raises(InferenceError, match="closed"):
            run(client.reserve("late", 0, "realworld", 1, 10, 30))
        with pytest.raises(InferenceError, match="not drained"):
            manager.router.open()
        run(client.finish("running", 0))
        manager.router.drain()
    finally:
        run(client.close())
        manager.shutdown()


def test_world_model_shutdown_after_partial_init(tmp_path, monkeypatch):
    cfg = make_cfg(tmp_path)
    policy = RolloutWorker(cfg, models=MODELS)
    wm = WorldModelWorker(cfg, models=MODELS)
    manager = RolloutManager(
        cfg, LocalWorkers([policy]), world_models=LocalWorkers([wm])
    )
    closed = []

    def fail(*args):
        raise RuntimeError("policy unavailable")

    monkeypatch.setattr(policy, "init", fail)
    monkeypatch.setattr(
        "_fakes.rollout.FakeWorldModel.close", lambda self: closed.append(self)
    )
    with pytest.raises(RuntimeError, match="policy unavailable"):
        manager.init_workers()
    assert manager.router is None
    manager.shutdown()
    manager.shutdown()
    assert closed == [wm.model]


@pytest.mark.parametrize("routes", [[], [[]], [[-1]], [[1]]])
def test_invalid_world_model_routes_fail_before_loading(tmp_path, routes):
    cfg = make_cfg(tmp_path)
    with pytest.raises(ValueError, match="valid route"):
        RolloutManager(
            cfg, LocalWorkers([RolloutWorker(cfg, models=MODELS)]), routes=routes
        )
