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

"""Fixed-scene simulator evaluation on the rollout GPUs.

The driver's :class:`SceneEvaluator` puts every episode of the embodiment's
:class:`~rehearsal.core.embodiment.ScenePlan` (longest first) in one
:class:`EpisodeQueue` and asks each rollout worker to evaluate. A worker
wakes only its policy and runs ``slots_per_gpu`` persistent simulator slots
on its GPU (:func:`run_slots`); a free slot claims the next episode, so all
GPUs drain one queue. The policy serves the slots one call at a time, each
episode on its own random stream (:class:`EpisodePolicy`), so an episode's
actions depend only on its seed. A simulator that fails is restarted and the
episode rerun, ``plan.attempts`` times in all; an episode that never
completes counts as failed (``eval/failed_episodes``).

Results go to ``<out>/global_step_<N>/``: ``episodes.jsonl``,
``per_task.csv`` and ``summary.json``.
"""

from __future__ import annotations

import csv
import itertools
import json
import threading
import time
import traceback
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch

from rehearsal.core.embodiment import SceneEpisode, ScenePlan, SceneSimulator
from rehearsal.ray.pool import WorkerPool
from rehearsal.utils.logging import get_logger


class EpisodeSource(Protocol):
    def claim(self) -> SceneEpisode | None: ...


class EpisodeQueue:
    """Hands out episodes in order, each once; safe across threads and as a
    Ray actor."""

    def __init__(self, episodes: Iterable[SceneEpisode]) -> None:
        self._episodes = list(episodes)
        self._next = 0
        self._lock = threading.Lock()

    def claim(self) -> SceneEpisode | None:
        with self._lock:
            if self._next >= len(self._episodes):
                return None
            episode = self._episodes[self._next]
            self._next += 1
            return episode

    def remaining(self) -> int:
        with self._lock:
            return len(self._episodes) - self._next


class RemoteQueue:
    """An :class:`EpisodeQueue` Ray actor, called like a local one."""

    def __init__(self, handle: Any) -> None:
        self.handle = handle

    def claim(self) -> SceneEpisode | None:
        import ray

        return ray.get(self.handle.claim.remote())

    def remaining(self) -> int:
        import ray

        return int(ray.get(self.handle.remaining.remote()))

    def close(self) -> None:
        import ray

        ray.kill(self.handle)


def ray_queue(episodes: Sequence[SceneEpisode]) -> RemoteQueue:
    """An episode queue every rollout worker can claim from."""
    import ray

    actor = ray.remote(EpisodeQueue).options(num_cpus=0)
    return RemoteQueue(actor.remote(list(episodes)))


class EpisodePolicy:
    """One policy serving several episodes, each on its own random stream.

    ``predict(observation)`` returns actions ``[1, ..., A]``. A call runs
    under a lock, inside :func:`torch.random.fork_rng`: the episode's first
    call seeds the stream with its seed, later calls continue it, and the
    caller's random state is left as it was.
    """

    def __init__(
        self, predict: Callable[[dict[str, Any]], Any], device: torch.device
    ) -> None:
        self.predict = predict
        self.device = device
        self._lock = threading.Lock()
        self._streams: dict[Any, tuple[torch.Tensor, torch.Tensor | None]] = {}
        self.calls = 0

    def act(self, key: Any, seed: int, observation: dict[str, Any]) -> np.ndarray:
        cuda = self.device.type == "cuda"
        devices = [self.device.index or 0] if cuda else []
        with self._lock, torch.random.fork_rng(devices=devices):
            if key in self._streams:
                cpu, gpu = self._streams[key]
                torch.set_rng_state(cpu)
                if cuda:
                    torch.cuda.set_rng_state(gpu, devices[0])
            else:
                torch.manual_seed(int(seed))
            with torch.inference_mode():
                actions = self.predict(observation)
            self._streams[key] = (
                torch.get_rng_state().clone(),
                torch.cuda.get_rng_state(devices[0]).clone() if cuda else None,
            )
            self.calls += 1
            chunk = torch.as_tensor(actions)[0]
            chunk = chunk.reshape(-1, chunk.shape[-1]).float().cpu()
        if not torch.isfinite(chunk).all():
            raise ValueError("The policy returned non-finite actions.")
        return chunk.numpy().copy()

    def end(self, key: Any) -> None:
        with self._lock:
            self._streams.pop(key, None)


def run_episode(
    simulator: SceneSimulator,
    policy: EpisodePolicy,
    episode: SceneEpisode,
    *,
    replan_steps: int,
) -> dict[str, Any]:
    """Run ``episode`` to success or its horizon; returns its record."""
    started = time.monotonic()
    key = (episode.task, episode.scene, time.monotonic_ns(), threading.get_ident())
    observation, meta = simulator.reset_scene(episode)
    reset_s = time.monotonic() - started
    horizon = int(meta["horizon"])
    steps, success, calls, policy_s = 0, False, 0, 0.0
    try:
        while steps < horizon and not success:
            called = time.monotonic()
            actions = policy.act(key, episode.seed, observation)
            policy_s += time.monotonic() - called
            calls += 1
            observation, info = simulator.step(
                actions[:replan_steps], max_steps=min(replan_steps, horizon - steps)
            )
            steps += int(info["steps"])
            success = bool(info["success"])
    finally:
        policy.end(key)
    return {
        "task": episode.task,
        "scene": int(episode.scene),
        "seed": int(episode.seed),
        "success": success,
        "steps": steps,
        **meta,
        "policy_calls": calls,
        "reset_s": reset_s,
        "policy_s": policy_s,
        "seconds": time.monotonic() - started,
    }


def run_slots(
    queue: EpisodeSource,
    make_simulator: Callable[[int, int], SceneSimulator],
    policy: EpisodePolicy,
    *,
    slots: int,
    replan_steps: int,
    attempts: int,
    log: Callable[[str], None] = get_logger().info,
) -> list[dict[str, Any]]:
    """Run ``slots`` simulator slots until ``queue`` is empty.

    ``make_simulator(slot, start)`` starts slot ``slot``'s ``start``-th
    simulator. An episode whose simulator fails is rerun in a fresh one, up
    to ``attempts`` runs; then it is recorded as failed. A slot whose
    simulator fails to start ``attempts`` times in a row stops after
    recording its episode: the queue's remaining episodes are left to the
    other slots.
    """
    records: list[dict[str, Any]] = []
    lock = threading.Lock()

    def record(item: dict[str, Any]) -> None:
        with lock:
            records.append(item)

    def slot(lane: int) -> None:
        simulator: SceneSimulator | None = None
        starts = itertools.count()
        failed_starts = 0
        try:
            while failed_starts < attempts and (episode := queue.claim()) is not None:
                errors: list[str] = []
                result = None
                for attempt in range(attempts):
                    try:
                        if simulator is None:
                            try:
                                simulator = make_simulator(lane, next(starts))
                            except Exception:
                                failed_starts += 1
                                raise
                            failed_starts = 0
                        result = run_episode(
                            simulator, policy, episode, replan_steps=replan_steps
                        )
                        break
                    except Exception as error:
                        errors.append(repr(error)[:2000])
                        log(
                            f"slot {lane}: {episode.task} scene {episode.scene} "
                            f"attempt {attempt}: {error!r}\n{traceback.format_exc()}"
                        )
                        if simulator is not None:
                            try:
                                simulator.close()
                            except Exception:
                                pass
                        simulator = None
                        if failed_starts >= attempts:
                            break
                if result is None:
                    result = {
                        "task": episode.task,
                        "scene": int(episode.scene),
                        "seed": int(episode.seed),
                        "success": False,
                        "steps": 0,
                        "failed": True,
                    }
                result.update(slot=lane, retries=len(errors), errors=errors)
                record(result)
                log(
                    f"slot {lane}: {episode.task} scene {episode.scene} "
                    f"{'success' if result['success'] else 'failure'}"
                    f"{' (simulator failed)' if result.get('failed') else ''}, "
                    f"{result['steps']} steps"
                )
        finally:
            if simulator is not None:
                simulator.close()

    threads = [
        threading.Thread(
            target=slot, args=(lane,), daemon=True, name=f"eval-slot{lane}"
        )
        for lane in range(slots)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return records


def summarize(
    records: Sequence[dict[str, Any]], plan: ScenePlan
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Metrics and per-task rows of one evaluation's records."""
    tasks: dict[str, list[dict[str, Any]]] = {}
    for episode in plan.episodes:
        tasks.setdefault(episode.task, [])
    for item in records:
        tasks.setdefault(item["task"], []).append(item)
    rows = []
    metrics: dict[str, float] = {}
    for task in sorted(tasks):
        items = tasks[task]
        successes = sum(bool(item["success"]) for item in items)
        rate = successes / len(items) if items else 0.0
        rows.append(
            {
                "task": task,
                "episodes": len(items),
                "successes": successes,
                "success_rate": rate,
                "failed": sum(bool(item.get("failed")) for item in items),
            }
        )
        metrics[f"eval/{task}/success_rate"] = rate
    total = len(records)
    metrics.update(
        {
            "eval/success_rate": (
                sum(bool(item["success"]) for item in records) / total if total else 0.0
            ),
            "eval/episodes": float(total),
            "eval/failed_episodes": float(
                sum(bool(item.get("failed")) for item in records)
            ),
            "eval/simulator_retries": float(
                sum(int(item.get("retries", 0)) for item in records)
            ),
            "eval/steps_mean": (
                float(np.mean([item["steps"] for item in records])) if total else 0.0
            ),
        }
    )
    return metrics, rows


def write_results(
    directory: Path,
    records: Sequence[dict[str, Any]],
    rows: Sequence[dict[str, Any]],
    summary: dict[str, Any],
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    ordered = sorted(records, key=lambda item: (item["task"], item["scene"]))
    with (directory / "episodes.jsonl").open("w") as stream:
        for item in ordered:
            stream.write(json.dumps(item, sort_keys=True) + "\n")
    with (directory / "per_task.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["task", "episodes", "successes", "success_rate", "failed"],
        )
        writer.writeheader()
        writer.writerows(rows)
    temporary = directory / "summary.json.tmp"
    temporary.write_text(json.dumps(summary, indent=1, sort_keys=True))
    temporary.replace(directory / "summary.json")


class SceneEvaluator:
    """Runs a fixed-scene evaluation on the rollout workers (driver side).

    Args:
        plan: The episodes and protocol.
        workers: The rollout workers (:meth:`RolloutWorker.evaluate`).
        out_root: Results go to ``out_root/global_step_<N>``.
        queue: Makes the episode queue the workers share (a Ray actor in a
            run; a local queue by default).
    """

    def __init__(
        self,
        plan: ScenePlan,
        workers: WorkerPool,
        out_root: str | Path,
        *,
        queue: Callable[[Sequence[SceneEpisode]], EpisodeSource] = EpisodeQueue,
    ) -> None:
        if not plan.episodes:
            raise ValueError("The evaluation plan has no episodes.")
        self.plan = plan
        self.workers = workers
        self.out_root = Path(out_root)
        self.queue = queue

    @property
    def identity(self) -> Mapping[str, Any]:
        return self.plan.identity

    def run(self, step: int) -> dict[str, float]:
        """Evaluate the rollout policies after ``step`` updates; returns metrics."""
        started = time.perf_counter()
        directory = self.out_root / f"global_step_{int(step)}"
        directory.mkdir(parents=True, exist_ok=True)
        queue = self.queue(self.plan.episodes)
        settings = {
            "slots": self.plan.slots_per_gpu,
            "replan_steps": self.plan.replan_steps,
            "attempts": self.plan.attempts,
            "directory": str(directory),
        }
        try:
            results = self.workers.each(
                "evaluate", [(queue, int(step), settings)] * len(self.workers)
            )
        finally:
            close = getattr(queue, "close", None)
            if callable(close):
                close()
        records = [item for result in results for item in result["records"]]
        expected = {(episode.task, episode.scene) for episode in self.plan.episodes}
        seen = [(item["task"], item["scene"]) for item in records]
        if len(seen) != len(set(seen)) or set(seen) != expected:
            missing = sorted(expected - set(seen))
            raise RuntimeError(
                f"Evaluation at update {step} is incomplete: {len(missing)} of "
                f"{len(expected)} episodes never ran (e.g. {missing[:5]}); every "
                f"simulator slot failed to start. See {directory}."
            )
        metrics, rows = summarize(records, self.plan)
        seconds = time.perf_counter() - started
        for result in results:
            for key, value in result.get("metrics", {}).items():
                metrics[key] = max(metrics.get(key, 0.0), float(value))
        summary = {
            "global_step": int(step),
            "identity": dict(self.plan.identity),
            "success_rate": metrics["eval/success_rate"],
            "episodes": len(records),
            "successes": sum(bool(item["success"]) for item in records),
            "failed_episodes": int(metrics["eval/failed_episodes"]),
            "seconds": seconds,
            "workers": len(self.workers),
            "slots_per_gpu": self.plan.slots_per_gpu,
            "per_task": {row["task"]: row["success_rate"] for row in rows},
        }
        write_results(directory, records, rows, summary)
        metrics["perf/eval_time"] = seconds
        return metrics
