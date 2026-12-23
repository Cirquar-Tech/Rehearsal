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

"""The training loop in one process: a toy policy trained by one FSDP2 rank on
rollouts of fake models, with weight sync, checkpoints, resume and train_only."""

import json
import tempfile
import uuid
from dataclasses import replace

import pytest
import torch
import torch.distributed as dist
from _fakes.recipe import named_run, on_defaults, rollout_reward

from rehearsal.embodiment_config import resolve_config
from rehearsal.policies import policy_backend
from rehearsal.ray.pool import LocalWorkers
from rehearsal.rollout.manager import RolloutManager
from rehearsal.rollout.worker import RolloutWorker
from rehearsal.training.actor import TrainActor, trainer_spec
from rehearsal.training.loop import SavedRollouts, loop_options, rank_metrics, train
from rehearsal.training.metrics import metric_writer

pytestmark = pytest.mark.distributed


def make_cfg(
    tmp_path, *, recipe="gae", max_steps=3, group_size=2, gamma=0.99, **rollout
):
    cfg = on_defaults(
        {
            "env": {
                "train": {"env_type": "realworld", "max_imagined_chunks_per_episode": 3}
            },
            "algorithm": {
                "group_size": group_size,
                "rollout_epoch": 1,
                "update_epoch": 2,
                "gamma": gamma,
                "gae_lambda": 0.95,
                "clip_ratio_low": 0.2,
                "clip_ratio_high": 0.2,
            },
            "world_model_env": {"total_num_envs": 8, "model": {}},
            "reward_model": rollout_reward(),
            "world_model": {"seed": 3},
            "actor": {
                "seed": 11,
                "micro_batch_size": 4,
                "global_batch_size": 8,
                "model": {
                    "model_type": "_fakes.toy_policy:ToyBackend",
                    "seed": 0,
                    "mixed": False,
                },
                "optim": {
                    "lr": 1e-2,
                    "value_lr": 1e-2,
                    "adam_beta1": 0.9,
                    "adam_beta2": 0.999,
                    "clip_grad": 1.0,
                },
            },
            "weight_syncer": {"type": "tensors", "tensors": {"bucket_size": 128}},
            "runner": {
                "max_epochs": max_steps,
                "save_interval": 1,
                "resume_dir": None,
                "logger": {"log_path": str(tmp_path), "experiment_name": "exp"},
            },
            "rollout": {
                "context": {
                    "source": "_fakes.rollout:FakeSource",
                    "source_args": {"anchors": 6},
                },
                **rollout,
            },
        },
        algorithm=recipe,
    )
    return resolve_config(named_run(cfg))


def _join() -> None:
    """A one-rank process group over a file rendezvous: no port to pick."""
    if not dist.is_initialized():
        store = f"file://{tempfile.gettempdir()}/rehearsal_loop_{uuid.uuid4().hex}"
        dist.init_process_group("gloo", init_method=store, rank=0, world_size=1)


@pytest.fixture
def distributed_env(monkeypatch):
    """Calling the fixture's value leaves the process group, so the next
    trainer starts from a new one."""
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")

    def leave():
        if dist.is_initialized():
            dist.destroy_process_group()

    yield leave
    leave()


def run(cfg, *, evaluator=None, models="_fakes.rollout:build_toy_models"):
    """Run the loop on ``cfg``; returns (history, trainer checksum, rollout
    checksum or None, log lines). ``evaluator(worker, actor)`` makes the
    evaluator."""
    _join()
    actor = TrainActor(trainer_spec(cfg))
    actor.init()
    trainers = LocalWorkers([actor])
    lines = []
    options = loop_options(cfg)
    if cfg.rollout.load_dir:
        history = train(
            options,
            trainers,
            SavedRollouts(
                cfg.rollout.load_dir,
                embodiments=options.embodiments,
                validate_input=actor.backend.validate_replay_input,
            ),
            log=lines.append,
        )
        return history, actor.parameter_checksum(), None, lines
    worker = RolloutWorker(cfg, models=models, rank=0)
    workers = LocalWorkers([worker])
    manager = RolloutManager(cfg, workers)
    manager.init_workers()
    writer = metric_writer(cfg)
    try:
        history = train(
            options,
            trainers,
            manager,
            workers,
            log=lines.append,
            metrics=writer,
            evaluator=None if evaluator is None else evaluator(worker, actor),
        )
        return history, actor.parameter_checksum(), worker.policy_checksum(), lines
    finally:
        writer.close()
        manager.shutdown()


def test_filtered_step_shortage_stops_before_publish_or_train(tmp_path, monkeypatch):
    cfg = make_cfg(tmp_path, groups_per_step=4, group_size=1)
    options = replace(loop_options(cfg), branches_per_step=2, colocated=False)
    worker = RolloutWorker(cfg, models="_fakes.rollout:build_toy_models", rank=0)
    manager = RolloutManager(cfg, LocalWorkers([worker]))
    manager.init_workers()
    try:
        result = manager.generate(0)
        result.samples[0].steps[-1].reward_valid = False
        monkeypatch.setattr(manager, "generate", lambda step: result)
        monkeypatch.setattr(manager, "publish", lambda keys: pytest.fail("published"))
        trainers = LocalWorkers([object(), object()])
        with pytest.raises(ValueError, match="4 branches, got 3"):
            train(options, trainers, manager)
    finally:
        manager.shutdown()


@pytest.mark.parametrize("recipe", ["gae", "grpo"])
def test_the_loop_trains_syncs_and_commits(tmp_path, distributed_env, recipe):
    cfg = make_cfg(tmp_path, recipe=recipe)
    _join()
    initial = TrainActor(trainer_spec(cfg))
    initial.init()
    expected = {"actor", "critic"} if recipe == "gae" else {"actor"}
    assert set(initial.engine.optimizers) == expected
    untrained = initial.parameter_checksum()
    # The policy samples, so a group's members differ and carry a signal.
    history, trained, rollout, lines = run(
        cfg, models="_fakes.rollout:build_noisy_toy_models"
    )

    assert [m["step"] for m in history] == [0.0, 1.0, 2.0]
    assert trained != untrained
    for metrics in history:
        # The objective's gradient moves the policy, not weight decay alone.
        assert metrics["train/actor/grad_norm"] > 0
        if recipe == "grpo":
            assert "train/critic/grad_norm" not in metrics
            zero = "rollout/advantage/zero_variance_group_fraction"
            assert metrics[zero] < 1.0
        else:
            assert metrics["train/critic/grad_norm"] > 0
    # After the last sync the rollout policy is the trained policy.
    assert rollout == trained
    for metrics in history:
        assert metrics["train/steps"] >= 2  # two update epochs
        assert metrics["perf/sync_buckets"] >= 1
        if recipe == "grpo":
            assert "train/groups" in metrics
        assert metrics["rollout/branches"] == 8.0
        assert metrics["train/branches"] == metrics["train/realworld/branches"] == 8.0
        assert metrics["train/realworld/rows"] == metrics["train/rows"]
        assert metrics["train/realworld/ratio"] == pytest.approx(metrics["train/ratio"])
        assert (
            metrics["perf/rollout/branches_per_sec"] == 8 / metrics["perf/rollout_time"]
        )
        assert "perf/rollout/branches_per_gpu_sec" not in metrics
        assert "perf/train/rows_off_home" not in metrics
        assert "perf/trainer_sleep_time" not in metrics
        assert "perf/rollout_sleep_time" not in metrics
    # Rollouts after the first update come from updated weights.
    assert history[0]["rollout/score_mean"] != history[2]["rollout/score_mean"]
    root = tmp_path / "exp/checkpoints"
    assert sorted(p.name for p in root.iterdir()) == [
        "global_step_1",
        "global_step_2",
        "global_step_3",
    ]
    last = root / "global_step_3"
    state = json.loads((last / "state.json").read_text())
    assert state["global_step"] == 3 and "selection" in state["rollout"]
    assert (last / "_COMMITTED.json").is_file()
    weights = torch.load(last / "actor/model_state_dict/full_weights.pt")
    assert "head.weight" in weights
    # The metric sink gets each update, keyed by the updates completed.
    logged = [
        json.loads(line)
        for line in (tmp_path / "metrics.jsonl").read_text().splitlines()
    ]
    assert [row["global_step"] for row in logged] == [1, 2, 3]
    assert logged[2]["train/loss"] == history[2]["train/loss"]
    assert "step" not in logged[2] and "perf/step_time" in logged[2]
    assert sum("Committed" in line for line in lines) == 3


@pytest.mark.parametrize("recipe", ["gae", "grpo"])
def test_policy_plugin_trains_its_own_parameter_group(
    tmp_path, distributed_env, recipe
):
    cfg = make_cfg(tmp_path, recipe=recipe, max_steps=1)
    member = cfg.embodiments.realworld
    member.actor.model.model_type = "_fakes.toy_policy:AdapterBackend"
    if recipe == "gae":
        member.actor.model.critic.type = "linear"
    member.actor.model.adapter_lr = 0.003
    spec = trainer_spec(cfg)
    assert spec.embodiments == ("realworld",)
    assert "embodiments" not in spec.model_cfg
    initial = policy_backend(member).build(spec.model_cfg)
    history, trained, rollout, _ = run(
        cfg, models="_fakes.rollout:build_noisy_toy_models"
    )
    assert trained == rollout
    weights = (
        tmp_path
        / "exp/checkpoints/global_step_1/actor/model_state_dict/full_weights.pt"
    )
    assert not torch.equal(torch.load(weights)["head.weight"], initial.head.weight)
    assert history[0]["train/lr/adapter"] == pytest.approx(0.003)
    assert history[0]["train/lr/policy"] == pytest.approx(cfg.actor.optim.lr)
    assert ("train/critic/grad_norm" in history[0]) == (recipe == "gae")
    assert "train/lr/critic_backbone" not in history[0]


def test_grouped_critic_update_uses_custom_targets_and_branch_weights(
    tmp_path, distributed_env
):
    cfg = make_cfg(tmp_path, recipe="ppo", max_steps=1, group_size=4)
    cfg.algorithm.advantage_fn = "_fakes.algorithm:relative_with_values"
    cfg.algorithm.bootstrap = False
    cfg.algorithm.reduction = "branch_mean"
    cfg.algorithm.value_chunks = "first"
    cfg.algorithm.normalize_advantages = False
    history, trained, rollout, _ = run(
        cfg, models="_fakes.rollout:build_noisy_toy_models"
    )
    assert history[0]["train/branches"] == 8
    assert history[0]["train/groups"] == 2
    assert history[0]["train/actor/grad_norm"] > 0
    assert history[0]["train/critic/grad_norm"] > 0
    assert trained == rollout


def test_custom_objective_settings_need_only_build(tmp_path, distributed_env):
    cfg = make_cfg(tmp_path, max_steps=1)
    cfg.algorithm.objective = "_fakes.algorithm:CustomObjective"
    # Only the default objective loads the configured actor loss.
    cfg.algorithm.policy_loss_fn = "_fakes.algorithm:unused"
    history, *_ = run(cfg)
    assert history[0]["train/actor/grad_norm"] > 0
    assert history[0]["train/critic/grad_norm"] > 0


def test_sequence_advantage_trains_without_bootstrap_values(tmp_path, distributed_env):
    # The rollout asks the critic for no bootstrap value, so cut branches
    # reach the advantage estimator without one.
    cfg = make_cfg(tmp_path, recipe="sequence_advantage", group_size=1, gamma=1.0)
    history, trained, rollout, _ = run(
        cfg, models="_fakes.rollout:build_noisy_toy_models"
    )
    assert [m["step"] for m in history] == [0.0, 1.0, 2.0]
    assert rollout == trained
    for metrics in history:
        assert metrics["train/actor/grad_norm"] > 0
        assert metrics["train/critic/grad_norm"] > 0
        assert metrics["rollout/branches"] == 8.0
        assert "rollout/advantage/initial_value_abs_error" in metrics


#: One request per batch: the services batch by time, so on a busy machine the
#: batch sizes, and with them the last bits of the results, would vary by run.
UNBATCHED = {name: {"max_batch": 1} for name in ("policy", "world_model", "reward")}


@pytest.mark.parametrize("custom", [False, True])
def test_a_resumed_run_continues_as_if_never_interrupted(
    tmp_path, distributed_env, custom
):
    def recipe(directory, steps):
        cfg = make_cfg(tmp_path / directory, max_steps=steps, services=UNBATCHED)
        if custom:
            cfg.algorithm.advantage_fn = "rehearsal.training.advantages:gae"
            cfg.algorithm.policy_loss_fn = "_fakes.algorithm:clipped_loss"
        return cfg

    whole = recipe("whole", 4)
    history, trained, rollout, _ = run(whole)

    first = recipe("split", 2)
    run(first)
    distributed_env()
    second = recipe("split", 4)
    second.runner.resume_dir = str(tmp_path / "split/exp/checkpoints/global_step_2")
    resumed_history, resumed, resumed_rollout, lines = run(second)

    assert any("Resumed" in line for line in lines)
    assert [m["step"] for m in resumed_history] == [2.0, 3.0]
    assert resumed == trained and resumed_rollout == rollout
    for got, want in zip(resumed_history, history[2:], strict=True):
        assert got["rollout/score_mean"] == want["rollout/score_mean"]
        assert got["train/loss"] == want["train/loss"]


def _retiring_cfg(path, max_steps):
    """GRPO whose sampler retires anchors whose groups score full marks."""
    return make_cfg(
        path,
        recipe="grpo",
        max_steps=max_steps,
        context={
            "source": "_fakes.rollout:FakeSource",
            "source_args": {"anchors": 6},
            "sampler": "retire_full",
        },
    )


def test_retired_anchors_end_the_run_and_survive_a_resume(tmp_path, distributed_env):
    """Every verdict reaches full marks, so every drawn anchor retires: the
    pool shrinks to nothing, the run commits and ends, and a resumed run
    retires the same anchors at the same updates."""
    models = "_fakes.rollout:build_full_marks_models"
    history, _, _, lines = run(_retiring_cfg(tmp_path / "whole", 10), models=models)
    retired = [m["rollout/sampler/retired"] for m in history]
    left = [m["rollout/sampler/remaining_anchors"] for m in history]
    assert retired == sorted(retired) and retired[-1] == 6.0
    assert [a + b for a, b in zip(retired, left, strict=True)] == [6.0] * len(history)
    assert len(history) < 10
    assert any("No rollouts left" in line for line in lines)
    last = tmp_path / f"whole/exp/checkpoints/global_step_{len(history)}"
    assert (last / "_COMMITTED.json").is_file()

    run(_retiring_cfg(tmp_path / "split", 1), models=models)
    distributed_env()
    second = _retiring_cfg(tmp_path / "split", 10)
    second.runner.resume_dir = str(tmp_path / "split/exp/checkpoints/global_step_1")
    resumed, _, _, _ = run(second, models=models)
    assert [m["rollout/sampler/retired"] for m in resumed] == retired[1:]


def test_train_only_reproduces_the_run_that_saved_its_rollouts(
    tmp_path, distributed_env, monkeypatch
):
    saved = tmp_path / "rollouts"
    cfg = make_cfg(tmp_path / "a", max_steps=2, save={"dir": str(saved)})
    history, trained, _, _ = run(cfg)
    distributed_env()

    # No live rollout workers need weights. The trainer stays resident.
    replay_cfg = make_cfg(tmp_path / "b", max_steps=5, load_dir=str(saved))
    replay_cfg.weight_syncer = None
    assert loop_options(replay_cfg).sync is None
    monkeypatch.setattr(TrainActor, "sleep", lambda self: pytest.fail("trainer slept"))
    replay, replayed, _, lines = run(replay_cfg)
    # Two steps were saved; the run ends there and keeps what it trained.
    assert [m["step"] for m in replay] == [0.0, 1.0]
    for metrics in replay:
        assert metrics["perf/replay_time"] > 0
        assert "perf/rollout_time" not in metrics
        assert "perf/rollout/branches_per_sec" not in metrics
        assert "perf/rollout/chunks_per_sec" not in metrics
        assert "perf/train/rows_off_home" not in metrics
        assert "perf/trainer_sleep_time" not in metrics
        assert "perf/rollout_sleep_time" not in metrics
    assert any("No rollouts left at update 2" in line for line in lines)
    assert replayed == trained
    assert [m["train/loss"] for m in replay] == [m["train/loss"] for m in history]
    assert (tmp_path / "b/exp/checkpoints/global_step_2/_COMMITTED.json").is_file()


def test_resume_rejects_unversioned_state_before_loading_weights(tmp_path):
    from rehearsal.training.checkpoint import load_checkpoint

    (tmp_path / "_COMMITTED.json").write_text("{}")
    (tmp_path / "state.json").write_text(json.dumps({"global_step": 1, "rollout": {}}))
    with pytest.raises(ValueError, match="incompatible checkpoint format"):
        load_checkpoint(tmp_path, [])


def test_checkpoints_are_never_overwritten_or_half_read(tmp_path, distributed_env):
    cfg = make_cfg(tmp_path, max_steps=1)
    run(cfg)
    distributed_env()
    with pytest.raises(FileExistsError, match="not overwritten"):
        run(cfg)
    distributed_env()
    broken = make_cfg(tmp_path / "other", max_steps=1)
    (tmp_path / "exp/checkpoints/global_step_1/_COMMITTED.json").unlink()
    broken.runner.resume_dir = str(tmp_path / "exp/checkpoints/global_step_1")
    with pytest.raises(ValueError, match="not a committed checkpoint"):
        run(broken)


class FakeEvaluator:
    """Records the policy version and residency it evaluates."""

    def __init__(self, worker, actor, protocol="test"):
        self.worker, self.actor = worker, actor
        self.identity = {"protocol": protocol}
        self.calls = []

    def run(self, step):
        self.calls.append(
            {
                "step": step,
                "version": self.worker.policy.version,
                "trainer_offloaded": self.actor.engine.offloaded,
                "rollout_resident": self.worker.models._resident,
            }
        )
        return {"eval/success_rate": 0.25 * len(self.calls), "perf/eval_time": 0.5}


def evaluating_cfg(tmp_path, max_steps, **runner):
    cfg = make_cfg(tmp_path, max_steps=max_steps, colocated=True)
    for key, value in runner.items():
        cfg.runner[key] = value
    return cfg


def test_the_loop_evaluates_synced_weights_at_start_and_every_interval(
    tmp_path, distributed_env
):
    cfg = evaluating_cfg(tmp_path, 3, eval_at_start=True, imagined_eval_interval=2)
    made = []

    def evaluator(worker, actor):
        made.append(FakeEvaluator(worker, actor))
        return made[0]

    history, _, _, lines = run(cfg, evaluator=evaluator)
    calls = made[0].calls
    # Before the first update, then after update 2, with update 2's weights.
    assert [c["step"] for c in calls] == [0, 2]
    assert [c["version"] for c in calls] == [0, 2]
    # Colocated: the trainer sleeps; the rollout models were put to sleep.
    assert all(c["trainer_offloaded"] for c in calls)
    assert not any(c["rollout_resident"] for c in calls)
    assert all(m["perf/train/rows_off_home"] == 0 for m in history)
    assert all(m["perf/trainer_sleep_time"] > 0 for m in history)
    assert all(m["perf/rollout_sleep_time"] > 0 for m in history)
    assert [m["step"] for m in history] == [0.0, 1.0, 2.0]
    assert "eval/success_rate" not in history[0]
    assert history[1]["eval/success_rate"] == 0.5
    assert history[1]["perf/eval_time"] == 0.5
    logged = [
        json.loads(line)
        for line in (tmp_path / "metrics.jsonl").read_text().splitlines()
    ]
    assert [row["global_step"] for row in logged] == [0, 1, 2, 3]
    assert logged[0]["eval/success_rate"] == 0.25
    assert sum("evaluation at update" in line for line in lines) == 2
    root = tmp_path / "exp/checkpoints"
    states = {
        step: json.loads((root / f"global_step_{step}/state.json").read_text())
        for step in (1, 2, 3)
    }
    assert states[1]["evaluation"] == {"identity": {"protocol": "test"}, "last_step": 0}
    # The evaluation of update 2 is in update 2's checkpoint.
    assert states[2]["evaluation"] == {"identity": {"protocol": "test"}, "last_step": 2}
    assert states[3]["evaluation"] == {"identity": {"protocol": "test"}, "last_step": 2}


def test_a_resumed_run_keeps_its_evaluation_protocol(tmp_path, distributed_env):
    first = evaluating_cfg(tmp_path, 2, eval_at_start=True, imagined_eval_interval=1)
    run(first, evaluator=FakeEvaluator)
    distributed_env()

    second = evaluating_cfg(
        tmp_path / "b", 4, eval_at_start=True, imagined_eval_interval=1
    )
    second.runner.resume_dir = str(tmp_path / "exp/checkpoints/global_step_2")
    made = []

    def evaluator(worker, actor):
        made.append(FakeEvaluator(worker, actor))
        return made[0]

    run(second, evaluator=evaluator)
    # The run evaluated before: no start evaluation on resume.
    assert [c["step"] for c in made[0].calls] == [3, 4]
    distributed_env()

    third = evaluating_cfg(tmp_path / "c", 4, imagined_eval_interval=1)
    third.runner.resume_dir = str(tmp_path / "exp/checkpoints/global_step_2")
    with pytest.raises(ValueError, match="another protocol"):
        run(third, evaluator=lambda w, a: FakeEvaluator(w, a, protocol="other"))


def test_trainer_times_are_the_slowest_ranks():
    ranks = [
        {
            "train/loss": 0.5,
            "perf/train/fetch_time": 1.0,
            "perf/train/peak_memory_gib": 9.0,
        },
        {
            "train/loss": 0.5,
            "perf/train/fetch_time": 4.0,
            "perf/train/peak_memory_gib": 9.0,
        },
    ]
    assert rank_metrics(ranks) == {
        "train/loss": 0.5,
        "perf/train/fetch_time": 4.0,
        "perf/train/peak_memory_gib": 9.0,
    }
