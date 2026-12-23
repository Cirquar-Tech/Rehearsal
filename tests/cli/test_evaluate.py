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

"""``python -m rehearsal.cli.evaluate`` with a fake policy and fake simulators."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from rehearsal.cli import evaluate
from rehearsal.core.observation import EMBODIMENTS
from rehearsal.embodiment_config import EmbodimentConfigs, resolve_config

TASKS = ["TaskA", "TaskB", "TaskC"]


class FakeSimulator:
    def __init__(self, task, *, horizon, success_at, frames):
        self.task = task
        self.horizon = horizon
        self.success_at = success_at
        self.frames = frames
        self.episode = -1
        self.steps = 0
        self.step_calls = []
        self.closed = False
        self.resets = []
        self.recording = None
        self.finished = []

    def _obs(self):
        return {
            "states": torch.full((1, 16), float(self.steps)),
            "images": {"left": torch.zeros(1, 2, 2, 3, dtype=torch.uint8)},
            "task_descriptions": [f"do {self.task}"],
        }

    def reset(self, *, record_path=None, metadata=None):
        self.episode += 1
        self.steps = 0
        self.resets.append((record_path, metadata))
        self.recording = record_path
        return self._obs(), {"layout_id": self.episode, "style_id": 9, "prompt": "p"}

    def step(self, actions, *, max_steps, frame_every=0):
        self.step_calls.append((self.episode, tuple(actions.shape), max_steps))
        success_at = self.success_at.get(self.episode)
        taken, success = 0, False
        for _ in range(min(len(actions), max_steps)):
            self.steps += 1
            taken += 1
            if success_at is not None and self.steps >= success_at:
                success = True
                break
        frames = (
            [np.zeros((16, 16, 3), dtype=np.uint8)] * taken
            if frame_every and self.frames
            else []
        )
        return self._obs(), {"success": success, "steps": taken, "frames": frames}

    def finish_episode(self, *, success):
        self.finished.append(success)
        path, self.recording = self.recording, None
        return path

    def close(self):
        self.closed = True


class FakeEmbodiment:
    name = "fake"

    def __init__(self):
        self.made = []
        self.success = {"TaskA": {0: 23, 2: 5}, "TaskB": {}, "TaskC": {1: 1}}
        self.horizon = {"TaskA": 50, "TaskB": 50, "TaskC": 40}
        self.frames = False
        self.exports = []

    def simulator_tasks(self, cfg):
        return list(TASKS)

    def make_simulator(self, simulator_cfg, task, *, render_device, log_path):
        simulator = FakeSimulator(
            task,
            horizon=self.horizon[task],
            success_at=self.success[task],
            frames=self.frames,
        )
        self.made.append(
            {
                "task": task,
                "render_device": render_device,
                "log_path": log_path,
                "simulator": simulator,
            }
        )
        return simulator

    def policy_states(self, cfg, observation):
        return -observation["states"]

    def export_recordings(self, recordings, root, *, receipt):
        self.exports.append((list(recordings), root, receipt))
        return root


class FakePolicy:
    def __init__(self, actions=None):
        self.seen = []
        self.actions = actions

    def predict_action_batch(self, *, env_obs, mode, compute_values):
        assert mode == "eval" and compute_values is False
        self.seen.append(env_obs)
        actions = self.actions if self.actions is not None else torch.zeros(1, 20, 12)
        return actions, {}


def _cfg():
    return OmegaConf.create(
        {
            "embodiments": {"fake": {}},
            "runner": {"float32_matmul_precision": "high"},
            "rollout": {"model": {"model_path": "${actor.model.model_path}"}},
            "actor": {
                "model": {
                    "model_type": "toy",
                    "model_path": "/your/path/policy",
                    "num_steps": 5,
                    "num_action_chunks": 20,
                }
            },
            "env": {
                "train": {"env_type": "fake"},
                "eval": {
                    "simulator": {
                        "split": "target",
                        "seed": 7,
                        "numpy_seed": 7,
                        "policy_seed": 0,
                        "episodes": 3,
                        "replan_steps": 20,
                        "tasks": None,
                    },
                },
            },
        }
    )


@pytest.fixture
def harness(monkeypatch):
    embodiment = FakeEmbodiment()
    policy = FakePolicy()
    calls = {"compose": [], "build": [], "embodiment": [], "validate": []}
    overrides_cfg = {}

    def compose(recipe, overrides):
        calls["compose"].append((recipe, list(overrides)))
        cfg = _cfg()
        for key, value in overrides_cfg.items():
            OmegaConf.update(cfg, key, value)
        return cfg

    class Backend:
        def validate_embodiments(self, cfgs):
            calls["shared"] = list(cfgs)

        def validate_offline_cfg(self, cfg, target):
            calls["validate"].append((cfg.env.train.env_type, target))

    def build_policy(cfg, checkpoint, device):
        calls["build"].append(
            (checkpoint, device, os.environ.get("CUDA_VISIBLE_DEVICES"))
        )
        return policy

    def embodiment_for_cfg(cfg):
        calls["embodiment"].append(cfg.env.train.env_type)
        return embodiment

    monkeypatch.setattr("rehearsal.examples.compose_example", compose)
    # Only the policy is validated; the full training validation must not run.
    monkeypatch.setattr(
        "rehearsal.config.validate_model_based_cfg",
        lambda cfg: pytest.fail("evaluation must not validate training assets"),
    )
    monkeypatch.setattr("rehearsal.policies.policy_backend", lambda cfg: Backend())
    calls["cfg"] = overrides_cfg
    monkeypatch.setattr("rehearsal.embodiments.embodiment_for_cfg", embodiment_for_cfg)
    monkeypatch.setattr(evaluate, "build_policy", build_policy)
    # main() pins the inference GPU in os.environ; restore it afterwards.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    return embodiment, policy, calls


def _read(path):
    return json.loads(path.read_text())


def test_main_writes_the_reference_result_layout(harness, tmp_path, capsys):
    embodiment, policy, calls = harness
    out = tmp_path / "results"
    code = evaluate.main(
        [
            "--config",
            "recipe_x",
            "--out",
            str(out),
            "--checkpoint",
            "/your/path/ckpt/global_step_5",
            "--infer-gpu",
            "2",
            "--render-gpu",
            "3",
            "actor.model.num_steps=5",
        ]
    )
    assert code == 0
    assert calls["compose"] == [("recipe_x", ["actor.model.num_steps=5"])]
    assert calls["embodiment"] == ["fake"]
    # Torch sees only the inference GPU; simulators render on the other.
    # The caller's CUDA_VISIBLE_DEVICES is left alone; indices count within it.
    assert calls["build"] == [("/your/path/ckpt/global_step_5", "cuda:2", "0,1,2,3")]
    assert [item["task"] for item in embodiment.made] == TASKS
    assert {item["render_device"] for item in embodiment.made} == {3}
    for item in embodiment.made:
        assert item["log_path"] == out / "tasks" / item["task"] / "simulator.log"
        assert item["simulator"].closed

    manifest = _read(out / "manifest.json")
    assert manifest["recipe"] == "recipe_x"
    assert manifest["overrides"] == ["actor.model.num_steps=5"]
    assert manifest["checkpoint"] == "/your/path/ckpt/global_step_5"
    assert manifest["initial_policy"] == "/your/path/policy"
    assert manifest["tasks"] == TASKS and manifest["episodes"] == 3
    assert manifest["shard"] == [0, 1]
    assert (manifest["infer_gpu"], manifest["render_gpu"]) == (2, 3)
    assert manifest["simulator"]["seed"] == 7 and manifest["policy_steps"] == 5

    # TaskA: success at 23 steps (two policy calls), failure, success at 5.
    task_a = out / "tasks" / "TaskA"
    first = _read(task_a / "episode_000.json")
    assert (first["success"], first["steps"], first["infer_calls"]) == (True, 23, 2)
    assert first["horizon"] == 50 and first["smoke_steps"] is None
    assert (first["layout_id"], first["style_id"], first["prompt"]) == (0, 9, "p")
    second = _read(task_a / "episode_001.json")
    assert (second["success"], second["steps"], second["infer_calls"]) == (
        False,
        50,
        3,
    )
    third = _read(task_a / "episode_002.json")
    assert (third["success"], third["steps"]) == (True, 5)
    simulator_a = embodiment.made[0]["simulator"]
    # Each call executes 20 actions; the last one only what the horizon allows.
    assert [call for call in simulator_a.step_calls if call[0] == 1] == [
        (1, (20, 12), 20),
        (1, (20, 12), 20),
        (1, (20, 12), 10),
    ]
    assert _read(task_a / "stats.json")["successes"] == 2
    assert _read(task_a / "stats.json")["success_rate"] == pytest.approx(2 / 3)

    summary = _read(out / "summary.json")
    assert summary["num_episodes"] == 9
    # TaskA 2, TaskB 0, TaskC 1.
    assert summary["successes"] == 3
    assert summary["success_rate"] == pytest.approx(3 / 9)
    assert [item["task"] for item in summary["tasks"]] == TASKS
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1]) == {
        "num_episodes": 9,
        "successes": 3,
        "success_rate": pytest.approx(3 / 9),
    }
    # The policy reads the embodiment's policy states (here: negated).
    assert policy.seen[0]["states"][0, 0].item() == 0.0
    assert policy.seen[1]["states"][0, 0].item() == -20.0
    assert policy.seen[0]["task_descriptions"] == ["do TaskA"]
    assert {tuple(obs[EMBODIMENTS]) for obs in policy.seen} == {("fake",)}
    assert not list(out.rglob("*.tmp"))


def test_max_steps_caps_each_episode(harness, tmp_path):
    embodiment, _, _ = harness
    out = tmp_path / "smoke"
    assert (
        evaluate.main(
            [
                "--config",
                "r",
                "--out",
                str(out),
                "--tasks",
                "TaskB",
                "--episodes",
                "1",
                "--max-steps",
                "30",
            ]
        )
        == 0
    )
    record = _read(out / "tasks/TaskB/episode_000.json")
    assert (record["steps"], record["smoke_steps"], record["horizon"]) == (30, 30, 50)
    assert embodiment.made[0]["simulator"].step_calls == [
        (0, (20, 12), 20),
        (0, (20, 12), 10),
    ]
    assert _read(out / "manifest.json")["max_steps"] == 30


def test_tasks_keep_recipe_order_and_shards_take_every_nth(harness, tmp_path):
    embodiment, _, _ = harness
    out = tmp_path / "subset"
    evaluate.main(
        [
            "--config",
            "r",
            "--out",
            str(out),
            "--tasks",
            "TaskC,TaskA",
            "--episodes",
            "1",
        ]
    )
    assert _read(out / "manifest.json")["tasks"] == ["TaskA", "TaskC"]
    assert sorted(path.name for path in (out / "tasks").iterdir()) == ["TaskA", "TaskC"]
    embodiment.made.clear()
    out = tmp_path / "shard"
    evaluate.main(
        ["--config", "r", "--out", str(out), "--shard", "1/2", "--episodes", "1"]
    )
    assert [item["task"] for item in embodiment.made] == ["TaskB"]
    manifest = _read(out / "manifest.json")
    assert manifest["shard"] == [1, 2] and manifest["tasks"] == ["TaskB"]


def test_unknown_tasks_are_refused_before_any_output(harness, tmp_path, capsys):
    embodiment, _, calls = harness
    out = tmp_path / "unknown"
    code = evaluate.main(["--config", "r", "--out", str(out), "--tasks", "TaskA,Nope"])
    assert code == 2
    assert "['Nope']" in capsys.readouterr().err
    assert not out.exists()
    assert calls["build"] == [] and embodiment.made == []


def test_non_empty_results_directory_is_refused(harness, tmp_path, capsys):
    _, _, calls = harness
    out = tmp_path / "used"
    out.mkdir()
    (out / "summary.json").write_text("{}")
    assert evaluate.main(["--config", "r", "--out", str(out)]) == 2
    assert "not empty" in capsys.readouterr().err
    assert calls["compose"] == []
    assert (out / "summary.json").read_text() == "{}"
    # An existing empty directory is fine.
    empty = tmp_path / "empty"
    empty.mkdir()
    assert evaluate.main(["--config", "r", "--out", str(empty), "--episodes", "1"]) == 0


@pytest.mark.parametrize(
    "argv",
    [
        ["--infer-gpu", "1", "--render-gpu", "1"],
        ["--shard", "2/2"],
        ["--shard", "-1/2"],
        ["--shard", "x"],
        ["--shard", "1/y"],
        ["--episodes", "0"],
        ["--episodes", "-2"],
        ["--max-steps", "0"],
    ],
)
def test_bad_arguments_exit_with_usage(argv, tmp_path):
    with pytest.raises(SystemExit) as error:
        evaluate.parse_args(["--config", "r", "--out", str(tmp_path / "o"), *argv])
    assert error.value.code == 2


def test_parse_args_defaults_and_hydra_overrides(tmp_path):
    args = evaluate.parse_args(
        ["--config", "r", "--out", str(tmp_path), "a.b=1", "--shard", "1/3", "c=2"]
    )
    assert args.shard == (1, 3) and args.overrides == ["a.b=1", "c=2"]
    args = evaluate.parse_args(["--config", "r", "--out", str(tmp_path), "a.b=1"])
    assert args.shard == (0, 1)
    assert (args.infer_gpu, args.render_gpu) == (0, 1)
    assert args.overrides == ["a.b=1"]
    assert args.checkpoint is None and args.max_steps is None and not args.video


def test_non_finite_actions_stop_and_close_the_simulator(harness, tmp_path):
    embodiment, policy, _ = harness
    policy.actions = torch.full((1, 20, 12), float("nan"))
    with pytest.raises(ValueError, match="TaskA episode 0: non-finite actions"):
        evaluate.main(["--config", "r", "--out", str(tmp_path / "nan")])
    assert embodiment.made[0]["simulator"].closed


def test_video_writes_one_rollout_per_episode(harness, tmp_path):
    embodiment, _, _ = harness
    embodiment.frames = True
    out = tmp_path / "video"
    evaluate.main(
        [
            "--config",
            "r",
            "--out",
            str(out),
            "--tasks",
            "TaskA",
            "--episodes",
            "2",
            "--video",
        ]
    )
    first = _read(out / "tasks/TaskA/episode_000.json")
    second = _read(out / "tasks/TaskA/episode_001.json")
    assert first["video"].endswith("rollout_000_success.mp4")
    assert second["video"].endswith("rollout_001_failure.mp4")
    assert os.path.getsize(first["video"]) > 0


def test_build_policy_uses_rollout_weights_and_the_checkpoint(monkeypatch):
    built = []

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))

    model = Model()
    model.train()

    loaded = []

    class Backend:
        def model_config(self, configs):
            return configs["fake"]

        def build_for_evaluation(self, cfg):
            built.append(OmegaConf.to_container(cfg))
            return model

        def load_trained_weights(self, target, checkpoint):
            loaded.append((target, checkpoint))

    monkeypatch.setattr("rehearsal.policies.get_policy_backend", lambda name: Backend())
    cfg = OmegaConf.create(
        {
            "embodiments": {"fake": {"env": {"train": {"env_type": "fake"}}}},
            "actor": {
                "model": {
                    "model_type": "toy",
                    "model_path": "/your/path/actor",
                    "x": 1,
                }
            },
            "rollout": {"model": {"model_path": "/your/path/rollout"}},
        }
    )
    robots = EmbodimentConfigs(resolve_config(cfg))
    result = evaluate.build_policy(robots, None, "cpu")
    assert result is model and not model.training
    assert built == [{"model_type": "toy", "model_path": "/your/path/rollout", "x": 1}]
    assert loaded == []
    # The recipe's own actor config is left untouched.
    assert cfg.actor.model.model_path == "/your/path/actor"
    evaluate.build_policy(robots, "/your/path/run/global_step_3", "cpu")
    assert loaded == [(model, "/your/path/run/global_step_3")]


def test_main_validates_only_the_policy(harness, tmp_path):
    embodiment, _, calls = harness
    assert (
        evaluate.main(
            ["--config", "r", "--out", str(tmp_path / "o"), "--episodes", "1"]
        )
        == 0
    )
    assert calls["validate"] == [("fake", embodiment)]


def test_main_refuses_a_replan_mismatch_before_any_output(harness, tmp_path, capsys):
    embodiment, _, calls = harness
    calls["cfg"]["env.eval.simulator.replan_steps"] = 10
    out = tmp_path / "replan"
    assert evaluate.main(["--config", "r", "--out", str(out)]) == 2
    assert "replan_steps must equal" in capsys.readouterr().err
    assert not out.exists()
    assert calls["build"] == [] and embodiment.made == []


def test_episodes_flag_is_used_as_given(harness, tmp_path):
    out = tmp_path / "one"
    evaluate.main(["--config", "r", "--out", str(out), "--episodes", "1"])
    assert _read(out / "manifest.json")["episodes"] == 1
    assert _read(out / "summary.json")["num_episodes"] == 3


def test_record_exports_every_episode_with_its_recipe_task_index(harness, tmp_path):
    embodiment, _, _ = harness
    out = tmp_path / "rec"
    code = evaluate.main(
        [
            "--config",
            "recipe_r",
            "--out",
            str(out),
            "--record",
            "--tasks",
            "TaskC,TaskB",
            "--episodes",
            "2",
            "--checkpoint",
            "/your/path/ckpt/global_step_4",
            "--max-steps",
            "30",
        ]
    )
    assert code == 0
    ((recordings, root, receipt),) = embodiment.exports
    assert root == out / "dataset"
    # Episode order; task_index is the task's place in the full recipe list.
    assert recordings == [
        {
            "path": str(out / f"recordings/{task}/episode_{episode:03d}.hdf5"),
            "task": task,
            "task_index": TASKS.index(task),
        }
        for task in ("TaskB", "TaskC")
        for episode in range(2)
    ]
    assert receipt["recipe"] == "recipe_r"
    assert receipt["checkpoint"] == "/your/path/ckpt/global_step_4"
    assert receipt["initial_policy"] == "/your/path/policy"
    assert receipt["simulator"]["seed"] == 7 and receipt["max_steps"] == 30
    for item in embodiment.made:
        simulator = item["simulator"]
        assert len(simulator.finished) == 2
        for episode, (path, metadata) in enumerate(simulator.resets):
            assert path == out / f"recordings/{item['task']}/episode_{episode:03d}.hdf5"
            assert metadata["task"] == item["task"] and metadata["episode"] == episode
            assert metadata["checkpoint"] == "/your/path/ckpt/global_step_4"
            assert metadata["initial_policy"] == "/your/path/policy"
            assert metadata["simulator"]["split"] == "target"


def test_without_record_no_episode_is_recorded_or_exported(harness, tmp_path):
    embodiment, _, _ = harness
    out = tmp_path / "plain"
    evaluate.main(
        ["--config", "r", "--out", str(out), "--tasks", "TaskB", "--episodes", "3"]
    )
    assert embodiment.exports == []
    simulator = embodiment.made[0]["simulator"]
    assert [path for path, _ in simulator.resets] == [None, None, None]
    assert not (out / "recordings").exists() and not (out / "dataset").exists()


def test_a_recipe_over_several_embodiments_evaluates_one(harness, tmp_path, capsys):
    embodiment, policy, calls = harness
    calls["cfg"]["embodiments"] = {
        name: {"env": {"train": {"env_type": name}}} for name in ("fake", "other")
    }
    out = tmp_path / "mixed"
    assert evaluate.main(["--config", "r", "--out", str(out)]) == 2
    assert "--embodiment must choose a member" in capsys.readouterr().err
    assert (
        evaluate.main(
            [
                "--config",
                "r",
                "--out",
                str(out),
                "--embodiment",
                "fake",
                "--episodes",
                "1",
            ]
        )
        == 0
    )
    # The simulator and the checks are the embodiment's; the policy, which
    # serves every embodiment, reads which one each observation is.
    assert calls["validate"] == [("fake", embodiment)]
    assert calls["shared"] == ["fake", "other"]
    assert {tuple(obs[EMBODIMENTS]) for obs in policy.seen} == {("fake",)}


@pytest.mark.parametrize("key", ["model_path", "model_type"])
def test_evaluation_rejects_an_incompatible_first_robot(harness, tmp_path, key):
    _, _, calls = harness
    calls["cfg"]["embodiments"] = {
        "a": {
            "env": {"train": {"env_type": "a"}},
            "actor": {"model": {key: "different"}},
        },
        "fake": {"env": {"train": {"env_type": "fake"}}},
    }
    with pytest.raises(ValueError, match=key):
        evaluate.main(["--config", "r", "--out", str(tmp_path), "--embodiment", "fake"])
    assert not calls["build"]


def test_single_member_evaluation_accepts_its_name_only(harness, tmp_path, capsys):
    out = tmp_path / "single"
    args = ["--config", "r", "--out", str(out), "--embodiment"]
    assert evaluate.main([*args, "other"]) == 2
    assert "--embodiment must choose a member" in capsys.readouterr().err
    assert not out.exists()
    assert evaluate.main([*args, "fake"]) == 0
