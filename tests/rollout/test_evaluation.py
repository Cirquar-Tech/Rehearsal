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

"""Fixed-scene simulator evaluation with fake simulators: the shared queue,
per-episode random streams, simulator retries, the worker's evaluate and the
driver's results."""

from __future__ import annotations

import csv
import json
import threading

import pytest
import torch
from _fakes.recipe import named_run, on_defaults
from _fakes.rollout import P, frame

import rehearsal.embodiments
from rehearsal.core.embodiment import SceneEpisode, ScenePlan, SceneSimulator
from rehearsal.embodiment_config import resolve_config
from rehearsal.ray.pool import LocalWorkers
from rehearsal.rollout.evaluation import (
    EpisodePolicy,
    EpisodeQueue,
    SceneEvaluator,
    run_slots,
)
from rehearsal.rollout.worker import RolloutWorker

HORIZON = 3 * P


class FakeSceneSimulator(SceneSimulator):
    """Even scenes succeed in their second chunk; odd ones run to the horizon.

    ``fail(episode)`` decides whether a reset raises (a dying simulator).
    """

    started = 0

    def __init__(self, fail=lambda episode: False, *, log=None) -> None:
        type(self).started += 1
        self.fail = fail
        self.log = log
        self.closed = False
        self.episode = None

    def reset_scene(self, episode):
        assert not self.closed
        if self.fail(episode):
            raise RuntimeError(f"simulator died on {episode.task}/{episode.scene}")
        self.episode, self.steps = episode, 0
        observation = frame(torch.full((1, 3), float(episode.scene)), episode.task)
        return observation, {"horizon": HORIZON, "layout_id": episode.scene}

    def step(self, actions, *, max_steps):
        assert actions.shape == (P, 2) and max_steps <= P
        if self.log is not None:
            self.log.append((self.episode.task, self.episode.scene, actions.copy()))
        self.steps += max_steps
        success = self.episode.scene % 2 == 0 and self.steps >= 2 * P
        observation = frame(torch.full((1, 3), float(self.steps)), self.episode.task)
        return observation, {"success": success, "steps": max_steps}

    def close(self):
        self.closed = True


def episodes(tasks=("a", "b"), scenes=3):
    return [
        SceneEpisode(task=t, scene=s, seed=1000 * i + s, cost=float(s))
        for i, t in enumerate(tasks)
        for s in range(scenes)
    ]


def plan(items, *, slots=2, attempts=3):
    return ScenePlan(
        episodes=tuple(items),
        identity={"tasks": sorted({e.task for e in items})},
        replan_steps=P,
        slots_per_gpu=slots,
        attempts=attempts,
    )


def noisy_policy():
    """Actions drawn from the random stream, so streams are visible."""

    def predict(observation):
        return torch.randn(1, P, 2) + observation["states"].mean()

    return EpisodePolicy(predict, torch.device("cpu"))


def test_the_queue_hands_out_every_episode_once_in_order():
    items = episodes(scenes=50)
    queue = EpisodeQueue(items)
    claimed, lock = [], threading.Lock()

    def drain():
        while (item := queue.claim()) is not None:
            with lock:
                claimed.append(item)

    threads = [threading.Thread(target=drain) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(claimed, key=items.index) == items
    assert queue.claim() is None and queue.remaining() == 0


def test_an_episode_s_actions_depend_only_on_its_seed():
    policy = noisy_policy()
    observation = frame(torch.zeros(1, 3))
    alone = [policy.act("a", 7, observation) for _ in range(3)]
    policy.end("a")
    torch.manual_seed(123)
    before = torch.get_rng_state()
    interleaved = []
    for _ in range(3):
        interleaved.append(policy.act("a", 7, observation))
        policy.act("b", 8, observation)
    # Same seed, same stream, whatever else the policy served.
    for x, y in zip(alone, interleaved, strict=True):
        assert (x == y).all()
    # Another seed is another stream; the caller's random state is untouched.
    assert not (policy.act("c", 8, observation) == alone[0]).all()
    assert torch.equal(torch.get_rng_state(), before)


def test_non_finite_actions_are_rejected():
    policy = EpisodePolicy(
        lambda observation: torch.full((1, P, 2), float("nan")), torch.device("cpu")
    )
    with pytest.raises(ValueError, match="non-finite"):
        policy.act("a", 1, frame(torch.zeros(1, 3)))


def run(items, make, *, slots=2, attempts=3):
    lines = []
    records = run_slots(
        EpisodeQueue(items),
        make,
        noisy_policy(),
        slots=slots,
        replan_steps=P,
        attempts=attempts,
        log=lines.append,
    )
    return {(r["task"], r["scene"]): r for r in records}, lines


def test_slots_run_every_episode_to_success_or_horizon():
    items = episodes()
    records, _ = run(items, lambda lane, start: FakeSceneSimulator())
    assert set(records) == {(e.task, e.scene) for e in items}
    for (task, scene), item in records.items():
        assert item["success"] == (scene % 2 == 0)
        assert item["steps"] == (2 * P if scene % 2 == 0 else HORIZON)
        assert item["policy_calls"] == item["steps"] // P
        assert item["retries"] == 0 and item["errors"] == []
        assert item["horizon"] == HORIZON and item["layout_id"] == scene


def test_actions_do_not_depend_on_how_episodes_share_slots():
    items = episodes()

    def actions(slots):
        log = []
        run(items, lambda lane, start: FakeSceneSimulator(log=log), slots=slots)
        by_episode = {}
        for task, scene, chunk in log:
            by_episode.setdefault((task, scene), []).append(chunk)
        return by_episode

    one, four = actions(1), actions(4)
    assert one.keys() == four.keys()
    for key in one:
        for x, y in zip(one[key], four[key], strict=True):
            assert (x == y).all()


def test_a_failing_simulator_is_restarted_and_its_episode_rerun():
    items = episodes()
    failures = {("a", 1): 1, ("b", 2): 5}
    seen: dict = {}

    def fail(episode):
        key = (episode.task, episode.scene)
        seen[key] = seen.get(key, 0) + 1
        return seen[key] <= failures.get(key, 0)

    records, lines = run(items, lambda lane, start: FakeSceneSimulator(fail))
    # One failure: the rerun in a fresh simulator completes.
    assert records[("a", 1)]["retries"] == 1
    assert records[("a", 1)]["steps"] == HORIZON
    assert "simulator died" in records[("a", 1)]["errors"][0]
    # Always failing: three runs, then a failed episode.
    assert records[("b", 2)]["failed"] and not records[("b", 2)]["success"]
    assert records[("b", 2)]["retries"] == 3 and seen[("b", 2)] == 3
    assert len(records) == len(items)
    assert any("attempt 2" in line for line in lines)


def test_slots_whose_simulators_never_start_stop():
    def make(lane, start):
        raise RuntimeError("no renderer")

    items = episodes()
    queue = EpisodeQueue(items)
    records = run_slots(
        queue,
        make,
        noisy_policy(),
        slots=2,
        replan_steps=P,
        attempts=3,
        log=lambda line: None,
    )
    # Each slot records the episode it held as failed and stops.
    assert len(records) == 2 and all(item["failed"] for item in records)
    assert queue.remaining() == len(items) - 2


class FakeEmbodiment:
    """The realworld embodiment with fake evaluation hooks: fake simulators."""

    def __init__(self, fail=lambda episode: False) -> None:
        from rehearsal.embodiments import get_embodiment

        self.fail = fail
        self.made = []
        self._real = get_embodiment("realworld")

    def __getattr__(self, name):
        return getattr(self._real, name)

    def make_scene_simulator(self, simulator_cfg, *, render_device, log_path):
        self.made.append((render_device, log_path))
        return FakeSceneSimulator(self.fail)

    def policy_states(self, cfg, observation):
        return observation["states"]


def make_worker(tmp_path, monkeypatch, embodiment, rank=0):
    cfg = on_defaults(
        {
            "env": {
                "train": {
                    "env_type": "realworld",
                    "max_imagined_chunks_per_episode": 3,
                },
                "eval": {"simulator": {"split": "target"}},
            },
            "algorithm": {"group_size": 2, "rollout_epoch": 1},
            "world_model_env": {"total_num_envs": 4, "model": {}},
            "world_model": {"seed": 3},
            "runner": {"logger": {"log_path": str(tmp_path)}},
            "rollout": {
                "context": {
                    "source": "_fakes.rollout:FakeSource",
                    "source_args": {"anchors": 4},
                }
            },
        }
    )
    original = rehearsal.embodiments.embodiment_for_cfg
    monkeypatch.setattr(
        rehearsal.embodiments,
        "embodiment_for_cfg",
        lambda cfg: (
            embodiment if cfg.env.train.env_type == "realworld" else original(cfg)
        ),
    )
    run = resolve_config(named_run(cfg))
    worker = RolloutWorker(run, models="_fakes.rollout:build_models", rank=rank)
    worker.init()
    predict = worker.models.policy.predict_action_batch

    def named_predict(env_obs, **kwargs):
        assert env_obs["embodiments"] == ["realworld"]
        return predict(env_obs, **kwargs)

    monkeypatch.setattr(worker.models.policy, "predict_action_batch", named_predict)
    return worker


def test_the_evaluator_writes_results_and_metrics(tmp_path, monkeypatch):
    embodiment = FakeEmbodiment(fail=lambda e: (e.task, e.scene) == ("b", 1))
    workers = [make_worker(tmp_path, monkeypatch, embodiment, rank=r) for r in (0, 1)]
    try:
        workers[0].sleep()
        items = episodes()
        evaluator = SceneEvaluator(
            plan(items), LocalWorkers(workers), tmp_path / "eval"
        )
        metrics = evaluator.run(10)
    finally:
        for worker in workers:
            worker.shutdown()

    # Even scenes succeed; b/1 never completes and counts as a failure.
    assert metrics["eval/episodes"] == 6.0
    assert metrics["eval/success_rate"] == pytest.approx(4 / 6)
    assert metrics["eval/a/success_rate"] == pytest.approx(2 / 3)
    assert metrics["eval/b/success_rate"] == pytest.approx(2 / 3)
    assert metrics["eval/failed_episodes"] == 1.0
    assert metrics["eval/simulator_retries"] == 3.0
    assert metrics["perf/eval_time"] > 0
    # The worker woke only its policy.
    assert workers[0].models._resident

    directory = tmp_path / "eval/global_step_10"
    rows = [
        json.loads(line)
        for line in (directory / "episodes.jsonl").read_text().splitlines()
    ]
    assert [(r["task"], r["scene"]) for r in rows] == sorted(
        (e.task, e.scene) for e in items
    )
    assert {r["worker"] for r in rows} <= {0, 1}
    with (directory / "per_task.csv").open() as stream:
        table = list(csv.DictReader(stream))
    assert [(r["task"], r["successes"], r["failed"]) for r in table] == [
        ("a", "2", "0"),
        ("b", "2", "1"),
    ]
    summary = json.loads((directory / "summary.json").read_text())
    assert summary["global_step"] == 10 and summary["episodes"] == 6
    assert summary["identity"]["tasks"] == ["a", "b"]
    assert (directory / "worker0.log").is_file()
    assert all(path.parent == directory / "simulators" for _, path in embodiment.made)


def test_an_evaluation_no_simulator_could_run_stops_training(tmp_path, monkeypatch):
    class Broken(FakeEmbodiment):
        def make_scene_simulator(self, simulator_cfg, *, render_device, log_path):
            raise RuntimeError("no renderer")

    worker = make_worker(tmp_path, monkeypatch, Broken())
    try:
        evaluator = SceneEvaluator(plan(episodes()), LocalWorkers([worker]), tmp_path)
        with pytest.raises(RuntimeError, match="incomplete"):
            evaluator.run(1)
    finally:
        worker.shutdown()
