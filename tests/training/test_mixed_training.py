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

"""Per-embodiment metrics, row assignments and training on two fake embodiments."""

import tempfile
import uuid
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from _fakes.mixed import mixed_training_cfg
from _fakes.recipe import algorithm_config

from rehearsal.ray.pool import LocalWorkers
from rehearsal.rollout.manager import RolloutManager
from rehearsal.rollout.sample import ChunkStep, Sample
from rehearsal.rollout.worker import RolloutWorker
from rehearsal.training.actor import TrainActor, mean_step_metrics, trainer_spec
from rehearsal.training.advantages import compute_advantages
from rehearsal.training.batch import collate, rank_plans
from rehearsal.training.loop import embodiment_counts, loop_options, train
from rehearsal.training.losses import PolicyTerms
from rehearsal.training.objective import MicroBatch, embodiment_sums, finish_metrics


def test_each_embodiment_reports_the_mean_over_its_rows():
    logprobs = torch.tensor([-1.0, -2.0, -3.0, -4.0])
    terms = PolicyTerms(
        loss=torch.tensor([1.0, 2.0, 3.0, 4.0]),
        log_ratio=logprobs,
        ratio=logprobs.exp(),
        clipped=torch.tensor([True, False, False, False]),
    )
    weights = torch.tensor([0.1, 0.2, 0.3, 0.4])
    batch = MicroBatch(
        policy_inputs={},
        old_logprobs=logprobs,
        advantages=logprobs,
        weights=weights,
        embodiments=("bajie", "realworld", "robocasa"),
        embodiment=torch.tensor([0, 1, 0, 1]),
    )
    sums = {**terms.metrics(weights), **embodiment_sums(terms.metrics, weights, batch)}
    metrics = finish_metrics({key: float(value) for key, value in sums.items()})
    own = torch.tensor([0.1, 0.0, 0.3, 0.0])
    assert metrics["train/bajie/policy_loss"] == pytest.approx(
        float((own * terms.loss).sum() / own.sum())
    )
    assert metrics["train/realworld/clip_fraction"] == 0.0
    assert metrics["train/bajie/clip_fraction"] == pytest.approx(0.25)
    # Every embodiment keeps its keys (ranks reduce the same ones); one
    # without rows reports nothing.
    assert "train/_embodiment/robocasa/policy_loss" in sums
    assert not any(key.startswith("train/robocasa/") for key in metrics)
    assert metrics["train/policy_loss"] == pytest.approx(3.0)
    assert not any("_embodiment" in key for key in metrics)


def test_an_embodiment_metric_averages_over_the_steps_with_its_rows():
    steps = [
        {"train/policy_loss": 1.0, "train/bajie/policy_loss": 2.0},
        {"train/policy_loss": 3.0, "train/realworld/policy_loss": 4.0},
        {"train/policy_loss": 5.0, "train/value_explained_variance": 0.6},
    ]
    metrics = mean_step_metrics(steps, ["bajie", "realworld"])
    assert metrics["train/policy_loss"] == 3.0
    assert metrics["train/bajie/policy_loss"] == 2.0
    assert metrics["train/realworld/policy_loss"] == 4.0
    # Every other metric is the mean over every step, as in a single run.
    assert metrics["train/value_explained_variance"] == pytest.approx(0.2)


def _branch(uid, group, embodiment, length):
    steps = [
        ChunkStep(
            policy_inputs={"x": torch.zeros(1)},
            actions=torch.zeros(2, 1),
            logprob=torch.tensor(0.0),
            value=None,
            reward=float(index + group),
            terminated=False,
            truncated=index == length - 1,
            policy_version=0,
        )
        for index in range(length)
    ]
    return Sample(
        uid=uid,
        group=(0, group),
        member=int(uid[-1]),
        task_id=group,
        steps=steps,
        embodiment=embodiment,
    )


def test_rows_carry_their_embodiment_into_every_micro_batch():
    samples = [
        _branch("0-0-0", 0, "realworld", 2),
        _branch("0-0-1", 0, "realworld", 1),
        _branch("0-1-0", 1, "bajie", 3),
        _branch("0-1-1", 1, "bajie", 1),
    ]
    advantages = compute_advantages(samples, algorithm_config("grpo"), critic=False)
    rows = collate(advantages, ("bajie", "realworld"))
    assert rows.embodiment.tolist() == [1, 1, 1, 0, 0, 0, 0]
    assert embodiment_counts(rows) == {
        "train/bajie/branches": 2.0,
        "train/bajie/rows": 4.0,
        "train/realworld/branches": 2.0,
        "train/realworld/rows": 3.0,
    }
    plans = rank_plans(
        rows,
        branches_per_step=4,
        update_epochs=1,
        world_size=2,
        micro_batch_rows=3,
        reduction="branch_mean",
        seed=0,
    )
    names = {sample.uid: sample.embodiment for sample in samples}
    for plan in plans:
        expected = [("bajie", "realworld").index(names[uid]) for uid, _ in plan.keys]
        assert plan.embodiment.tolist() == expected
        inputs = [{"x": torch.zeros(1)}] * len(plan.keys)
        for step, batches in zip(plan.steps, plan.micro_batches(inputs), strict=True):
            for micro, batch in zip(step, batches, strict=True):
                assert batch.embodiments == ("bajie", "realworld")
                assert torch.equal(batch.embodiment, plan.embodiment[micro.rows])


def _join() -> None:
    if not dist.is_initialized():
        store = f"file://{tempfile.gettempdir()}/rehearsal_mixed_{uuid.uuid4().hex}"
        dist.init_process_group("gloo", init_method=store, rank=0, world_size=1)


@pytest.fixture
def distributed_env(monkeypatch):
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    yield
    if dist.is_initialized():
        dist.destroy_process_group()


def _loop_cfg(tmp_path, recipe):
    cfg = mixed_training_cfg(tmp_path, recipe)
    cfg.weight_syncer = {"type": "tensors", "tensors": {"bucket_size": 128}}
    cfg.runner.max_epochs = 2
    cfg.runner.logger.experiment_name = "exp"
    return cfg


class _SparseObjective:
    def loss(self, module, backend, batch):
        loss = module.head.weight.sum() * 0 + batch.advantages.sum()
        return loss, {"train/loss": loss, **batch.policy_inputs}


def _metric_worker(rank, spec, store):
    def batch(metrics):
        return MicroBatch(
            policy_inputs={k: torch.tensor(float(v)) for k, v in metrics.items()},
            old_logprobs=torch.zeros(1),
            advantages=torch.tensor([float(rank + 1)]),
            weights=torch.ones(1),
            embodiments=spec.embodiments,
            embodiment=torch.tensor([rank]),
        )

    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2)
    try:
        actor = TrainActor(spec)
        actor.init()
        actor.objective = _SparseObjective()
        own = "train/_embodiment/realworld/score"
        first = batch(
            {
                f"train/aux_{rank}": rank + 1,
                own: (2, 12)[rank],
                f"{own}/_weight": (1, 3)[rank],
            }
        )
        # One key appears only on the second micro-batch of the first step.
        last = batch({"train/rare": 8} if rank else {})
        with patch.object(
            dist, "all_gather_object", wraps=dist.all_gather_object
        ) as gather:
            metrics = actor.update([[first, last], [batch({})]])
            assert metrics["train/aux_0"] == 0.5
            assert metrics["train/aux_1"] == 1.0
            assert metrics["train/rare"] == 4.0
            assert metrics["train/loss"] == (6 + 3) / 2
            assert metrics["train/realworld/score"] == (2 + 12) / (1 + 3)
            missing = actor.update([[batch({})]])
            assert missing["train/rare"] == 0.0
            assert "train/realworld/score" not in missing
            assert gather.call_count == 1

        # Only rank 1 emits the new metric. Both trainers must stop before step().
        with pytest.raises(ValueError, match="train/unseen"):
            actor.update([[batch({"train/unseen": 1} if rank else {})]])
        assert actor.engine.optimizer_steps == {"actor": 3}
    finally:
        dist.destroy_process_group()


@pytest.mark.distributed
def test_objective_metrics_use_the_first_steps_union(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    cfg = _loop_cfg(tmp_path, "grpo")
    cfg.actor.fsdp_config.sharding_strategy = "no_shard"
    store = f"file://{tmp_path}/metrics"
    mp.spawn(_metric_worker, args=(trainer_spec(cfg), store), nprocs=2)


@pytest.mark.distributed
@pytest.mark.parametrize(
    "recipe,custom",
    [
        ("gae", False),
        ("sequence_advantage", False),
        ("grpo", False),
        ("sequence_advantage", True),
    ],
)
def test_the_loop_trains_one_policy_on_both_embodiments(
    tmp_path, distributed_env, recipe, custom
):
    cfg = _loop_cfg(tmp_path, recipe)
    if custom:
        cfg.algorithm.policy_loss_fn = "_fakes.algorithm:clipped_loss"
    _join()
    actor = TrainActor(trainer_spec(cfg))
    actor.init()
    worker = RolloutWorker(cfg, models="_fakes.mixed:build_mixed_toy_models", rank=0)
    workers = LocalWorkers([worker])
    manager = RolloutManager(cfg, workers)
    manager.init_workers()
    try:
        options = loop_options(cfg)
        assert options.embodiments == ("bajie", "realworld")
        history = train(
            options,
            LocalWorkers([actor]),
            manager,
            workers,
            log=lambda line: None,
        )
    finally:
        manager.shutdown()
    assert len(history) == 2
    for metrics in history:
        assert metrics["train/actor/grad_norm"] > 0
        assert ("train/critic/grad_norm" in metrics) == (recipe != "grpo")
        branches = [metrics[f"train/{n}/branches"] for n in options.embodiments]
        assert sum(branches) == metrics["train/branches"]
        rows = [metrics[f"train/{n}/rows"] for n in options.embodiments]
        assert sum(rows) == metrics["train/rows"]
        if custom:
            assert metrics["train/custom/surrogate"] == metrics["train/policy_loss"]
        for name in options.embodiments:
            assert f"rollout/{name}/score_mean" in metrics
            assert f"train/{name}/ratio" in metrics
            assert (f"train/{name}/policy_loss" in metrics) == (not custom)
            if recipe in ("gae", "sequence_advantage"):
                assert f"train/{name}/value_loss" in metrics
    assert worker.policy_checksum() == actor.parameter_checksum()
