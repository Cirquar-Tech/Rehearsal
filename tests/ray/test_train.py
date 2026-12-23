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

"""``rehearsal.cli.train`` end to end on an explicitly owned CPU Ray cluster.

Run with ``RAY_ADDRESS`` pointing at a cluster you started for this test with
``tests/`` on its ``PYTHONPATH``; the test never discovers or joins a cluster
on its own.
"""

import json
import os

import pytest

pytestmark = pytest.mark.ray
pytest.importorskip("ray")

if "RAY_ADDRESS" not in os.environ:
    pytest.skip("set RAY_ADDRESS to an owned CPU Ray cluster", allow_module_level=True)

from _fakes.recipe import on_defaults, rollout_reward  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from rehearsal.cli.train import run_training  # noqa: E402
from rehearsal.embodiment_config import resolve_config  # noqa: E402

MODELS = "_fakes.rollout:build_toy_models"


def _cfg(log_path, **rollout):
    cfg = on_defaults(
        {
            "embodiments": {"realworld": {}},
            "env": {
                "train": {"env_type": "realworld", "max_imagined_chunks_per_episode": 3}
            },
            "algorithm": {
                "group_size": 2,
                "rollout_epoch": 1,
                "update_epoch": 1,
                "clip_ratio_low": 0.2,
                "clip_ratio_high": 0.2,
            },
            "world_model_env": {"total_num_envs": 8, "model": {}},
            "reward_model": rollout_reward(),
            "world_model": {"seed": 3},
            "actor": {
                "seed": 11,
                "ranks": 2,
                "micro_batch_size": 4,
                "global_batch_size": 8,
                "model": {
                    "model_type": "_fakes.toy_policy:ToyBackend",
                    "seed": 0,
                    "mixed": True,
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
                "max_epochs": 2,
                "save_interval": 2,
                "resume_dir": None,
                "logger": {"log_path": str(log_path), "experiment_name": "exp"},
            },
            "rollout": {
                "workers": 2,
                "context": {"source": "_fakes.rollout:FakeSource"},
                **rollout,
            },
        }
    )
    return resolve_config(cfg)


def test_two_ranks_train_on_two_workers_rollouts_then_replay_them(tmp_path):
    saved = tmp_path / "rollouts"
    history = run_training(
        _cfg(tmp_path / "a", save={"dir": str(saved)}), models=MODELS
    )
    assert [m["step"] for m in history] == [0.0, 1.0]
    assert all(m["rollout/branches"] == 8.0 for m in history)
    assert all(m["perf/sync_buckets"] >= 1 for m in history)
    assert all(m["perf/rollout/wm_http/branches"] >= 8 for m in history)
    assert all(
        m["perf/rollout/wm_router/branches"] == m["perf/rollout/wm_http/branches"]
        for m in history
    )
    assert all("perf/train/rows_off_home" not in m for m in history)
    report = json.loads((tmp_path / "a/deployment.json").read_text())
    assert report["phase"] == "finished"
    assert len(report["world_endpoints"]) == 2
    assert all("token" not in ep for ep in report["world_endpoints"])
    assert sorted(
        slot["trainer"]["rank"] for slot in report["slots"] if "trainer" in slot
    ) == [0, 1]
    committed = tmp_path / "a/exp/checkpoints/global_step_2"
    assert json.loads((committed / "_COMMITTED.json").read_text())["global_step"] == 2
    assert not (tmp_path / "a/exp/checkpoints/global_step_1").exists()
    # The run records its recipe and a line of metrics per update.
    assert OmegaConf.load(tmp_path / "a/config.yaml").actor.ranks == 2
    logged = [
        json.loads(line)
        for line in (tmp_path / "a/metrics.jsonl").read_text().splitlines()
    ]
    assert [row["global_step"] for row in logged] == [1, 2]
    assert logged[1]["train/loss"] == history[1]["train/loss"]

    # train_only: the saved rollouts give the same losses, with no rollout actor.
    for step in (0, 1):
        marker = saved / f"step_{step:06d}/_COMMITTED.json"
        manifest = json.loads(marker.read_text())
        assert manifest["step"] == step
        assert [r["samples"] for r in manifest["ranks"]] == [4, 4]
    replay = run_training(_cfg(tmp_path / "b", load_dir=str(saved)), models=MODELS)
    assert [m["train/loss"] for m in replay] == [m["train/loss"] for m in history]
    assert all("perf/train/rows_off_home" not in m for m in replay)
    assert "rollout/branches" not in replay[0]
    assert not any(k.startswith("perf/rollout/wm_router/") for k in replay[0])
    report = json.loads((tmp_path / "b/deployment.json").read_text())
    assert "world_endpoints" not in report and len(report["slots"]) == 2
    assert all(
        slot["trainer"]["pid"] > 0 and "policy" not in slot for slot in report["slots"]
    )


def test_external_functions_run_on_two_ranks_and_replay(tmp_path):
    saved = tmp_path / "saved"
    live = _cfg(tmp_path / "live", save={"dir": str(saved)})
    replay = _cfg(tmp_path / "replay", load_dir=str(saved))
    histories = []
    for cfg in (live, replay):
        cfg.runner.max_epochs = 1
        cfg.runner.save_interval = 0
        cfg.algorithm.advantage_fn = "_fakes.algorithm:weighted_grpo"
        cfg.algorithm.policy_loss_fn = "_fakes.algorithm:weighted_loss"
        cfg.algorithm.experiment = {"scale": "${algorithm.group_size}"}
        (report,) = run_training(cfg, models=MODELS)
        assert report["rollout/advantage/scale"] == 2.0
        assert report["train/custom/multiplier"] == pytest.approx(4.0)
        assert report["train/loss"] == report["train/policy_loss"]
        assert "train/value_loss" not in report
        histories.append(report)
    assert histories[0]["train/loss"] == histories[1]["train/loss"]


def _alive_nodes() -> int:
    import ray

    ray.init(address=os.environ["RAY_ADDRESS"])
    try:
        return sum(bool(node["Alive"]) for node in ray.nodes())
    finally:
        ray.shutdown()


def test_training_spans_two_nodes(tmp_path):
    """On a cluster of two four-CPU nodes, six actors need both: the trainer
    ranks form one job across the nodes and the weights cross to a rollout
    worker on the other node."""
    if _alive_nodes() < 2:
        pytest.skip("needs a Ray cluster of two nodes with four CPUs each")
    cfg = _cfg(tmp_path / "two")
    cfg.actor.ranks = 5
    cfg.rollout.workers = 1
    cfg.world_model_env.total_num_envs = 16
    # One optimizer step of all 16 branches: every one of the five ranks has rows.
    cfg.actor.global_batch_size = 16
    history = run_training(cfg, models=MODELS)
    assert [m["step"] for m in history] == [0.0, 1.0]
    assert all(m["rollout/branches"] == 16.0 for m in history)
    assert (tmp_path / "two/exp/checkpoints/global_step_2/_COMMITTED.json").is_file()
    slots = json.loads((tmp_path / "two/deployment.json").read_text())["slots"]
    trainer_nodes = [row["node"] for row in slots if "trainer" in row]
    rollout_nodes = [row["node"] for row in slots if "policy" in row]
    assert len(trainer_nodes) == 5 and len(set(trainer_nodes)) == 2
    # Bundles sort by IP then Ray node ID. Two local raylets can share one IP.
    assert sum(a != b for a, b in zip(trainer_nodes, trainer_nodes[1:])) == 1
    assert rollout_nodes and rollout_nodes[0] != trainer_nodes[0]


MIXED_MODELS = "_fakes.mixed:build_mixed_toy_models"


def _mixed_cfg(log_path, recipe, **rollout):
    from _fakes.mixed import mixed_training_cfg

    cfg = mixed_training_cfg(log_path, recipe, **rollout)
    cfg.actor.ranks = 2
    # Rollout workers must import the selected robot in their own process.
    cfg.embodiments.realworld.env.train.embodiment_path = "_fakes.robots:OffsetArm"
    cfg.weight_syncer = {"type": "tensors", "tensors": {"bucket_size": 128}}
    cfg.runner.max_epochs = 2
    cfg.runner.save_interval = 2
    cfg.runner.resume_dir = None
    cfg.runner.logger.experiment_name = "exp"
    cfg.rollout.workers = 2
    return cfg


@pytest.mark.parametrize("recipe", ["gae", "grpo"])
def test_two_ranks_train_one_policy_on_two_embodiments_then_replay(tmp_path, recipe):
    """Two fake embodiments on two rollout workers and two trainer ranks: each
    robot's metrics and resolved config, and the saved rollouts (rows of both
    robots in one layout) replay to the same losses."""
    from _fakes.mixed import NAMES

    saved = tmp_path / "rollouts"
    history = run_training(
        _mixed_cfg(tmp_path / "a", recipe, save={"dir": str(saved)}),
        models=MIXED_MODELS,
    )
    assert [m["step"] for m in history] == [0.0, 1.0]
    for metrics in history:
        assert metrics["rollout/branches"] == 8.0
        for kind in ("branches", "rows"):
            total = sum(metrics[f"train/{n}/{kind}"] for n in NAMES)
            assert total == metrics[f"train/{kind}"]
        for name in NAMES:
            assert f"rollout/{name}/score_mean" in metrics
            assert f"train/{name}/policy_loss" in metrics
    logs = tmp_path / "a/logs"
    run = OmegaConf.load(logs / "config.yaml")
    for name in NAMES:
        assert OmegaConf.load(logs / f"config.{name}.yaml").env.train.env_type == name
        assert run.embodiments[name].env.train.env_type == name

    replay = run_training(
        _mixed_cfg(tmp_path / "b", recipe, load_dir=str(saved)),
        models=MIXED_MODELS,
    )
    assert [m["train/loss"] for m in replay] == [m["train/loss"] for m in history]
    assert "rollout/branches" not in replay[0]
