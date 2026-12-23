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

"""Evaluate RoboCasa policies on the scenes used to record offline rollouts.

For each task, ``original_episode_id`` identifies scenes from 0 through
``scenes_per_task - 1``. The scene cache (``env.eval.simulator.scene_cache``) holds

- ``scene_bank.json.gz``: each scene's pre-reset scene RNG and its post-reset
  RNG and MuJoCo state, which every restored scene must equal;
- ``scene_meta/<task>/<scene>.pkl.gz``: captures that rebuild a scene in one
  reset (without one the scene bank's RNG is replayed, with retries);
- ``inputs/plan.json`` and ``inputs/<index>.npz``: each scene's recorded
  length and policy states, the first of which a restored scene must equal.

Each task and scene number initializes a separate NumPy SeedSequence.
An episode's actions do not depend on which others share its policy.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from numpy.random import SeedSequence

from rehearsal.core.embodiment import SceneEpisode, ScenePlan

SCENE_BANK = "scene_bank.json.gz"
PLAN = "inputs/plan.json"
SEED_RULE = "task_scene_seed_sequence_v1"
RENDER_MODES = ("every", "last")


def episode_seed(task: str, scene: int) -> int:
    """One repeatable uint32 seed per task and scene, independent of visit order."""
    sequence = SeedSequence([int(scene), *task.encode("utf-8")])
    return int(sequence.generate_state(1)[0])


def scene_meta_path(cache: str | Path, task: str, scene: int) -> Path:
    return Path(cache) / "scene_meta" / str(task) / f"{int(scene)}.pkl.gz"


@lru_cache(maxsize=4)
def cache_index(cache: str) -> dict[tuple[str, int], tuple[int, int]]:
    """``(task, scene) -> (input index, recorded length)`` of a scene cache."""
    path = Path(cache) / PLAN
    if not path.is_file():
        raise FileNotFoundError(f"{cache} is not a RoboCasa scene cache: no {PLAN}.")
    plan = json.loads(path.read_text())
    return {
        (str(row["task"]), int(row["episode"])): (int(index), int(row["length"]))
        for index, row in plan.items()
    }


def scene_plan(cfg: Any, tasks: list[str]) -> ScenePlan:
    """The episodes of ``tasks`` in ``env.eval.simulator``'s scene cache."""
    simulator = cfg.env.eval.simulator
    cache = Path(str(simulator.scene_cache))
    bank = cache / SCENE_BANK
    if not bank.is_file():
        raise FileNotFoundError(
            f"{cache} is not a RoboCasa scene cache: no {SCENE_BANK}."
        )
    index = cache_index(str(cache))
    per_task = int(simulator.scenes_per_task)
    if per_task < 1:
        raise ValueError("env.eval.simulator.scenes_per_task must be at least 1.")
    missing = [
        f"{task}/{scene}"
        for task in tasks
        for scene in range(per_task)
        if (task, scene) not in index
    ]
    if missing:
        raise ValueError(
            f"The scene cache {cache} lacks {len(missing)} scenes, e.g. {missing[:5]}."
        )
    episodes = sorted(
        (
            SceneEpisode(
                task=task,
                scene=scene,
                seed=episode_seed(task, scene),
                cost=float(index[(task, scene)][1]),
            )
            for task in tasks
            for scene in range(per_task)
        ),
        key=lambda episode: (-episode.cost, episode.task, episode.scene),
    )
    render = str(simulator.render)
    if render not in RENDER_MODES:
        raise ValueError(f"env.eval.simulator.render must be one of {RENDER_MODES}.")
    bank_info = bank.stat()
    identity: dict[str, Any] = {
        "version": 2,
        "mode": "robocasa_fixed_scene_v1",
        "seed_rule": SEED_RULE,
        "tasks": list(tasks),
        "scenes_per_task": per_task,
        "scene_bank_size": bank_info.st_size,
        "scene_bank_mtime_ns": bank_info.st_mtime_ns,
        "split": str(simulator.split),
        "seed": int(simulator.seed),
        "numpy_seed": int(simulator.numpy_seed),
        "replan_steps": int(simulator.replan_steps),
        "flow_steps": cfg.actor.model.num_steps,
    }
    return ScenePlan(
        episodes=tuple(episodes),
        identity=identity,
        replan_steps=int(simulator.replan_steps),
        slots_per_gpu=int(simulator.slots_per_gpu),
        attempts=int(simulator.episode_attempts),
    )
