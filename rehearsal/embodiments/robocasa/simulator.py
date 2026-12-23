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

"""RoboCasa simulator evaluation through the installed robocasa-eval runtime.

The simulator runs ``sim_server.py`` in the evaluation install's interpreter
(``env.eval.simulator.env_script`` sets it up; RoboCasa pins packages the
training runtime does not have). Rendering uses EGL on one GPU that holds no
CUDA context: on some GPUs, CUDA work and EGL readback in one process abort
after ~50 rounds, and two renderers on one GPU abort as well.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from rehearsal.core.embodiment import SceneEpisode, SceneSimulator, Simulator
from rehearsal.envs.sim_service import SimulatorProcess

SERVER = Path(__file__).with_name("sim_server.py")
#: Source the evaluation install, then pin one GPU for both EGL and the
#: robosuite device check (MUJOCO_EGL_DEVICE_ID must be visible).
LAUNCH = (
    'source "$1" >/dev/null && export CUDA_VISIBLE_DEVICES="$2" '
    'MUJOCO_EGL_DEVICE_ID="$2" && exec "$ROBOCASA_PYTHON" -u "$3"'
)


def batch_observation(raw: dict[str, Any]) -> dict[str, Any]:
    """The server's observation as a batch-of-one shared observation."""
    from rehearsal.embodiments.robocasa.poses import policy_to_native_state

    policy_state = np.asarray(raw["policy_state"], dtype=np.float32)
    return {
        "images": {
            name: torch.from_numpy(np.ascontiguousarray(image))[None]
            for name, image in raw["images"].items()
        },
        "states": torch.from_numpy(policy_to_native_state(policy_state))[None],
        "task_descriptions": [raw["prompt"]],
        # The simulator's own policy state, exact (no round trip).
        "extras": {"policy_states": torch.from_numpy(policy_state)[None]},
    }


class RoboCasaSimulator(Simulator):
    """One RoboCasa task: one environment, consecutive resets."""

    def __init__(
        self,
        *,
        task: str,
        env_script: str,
        split: str,
        seed: int,
        numpy_seed: int,
        render_device: int,
        log_path: Path | None = None,
    ) -> None:
        if not Path(env_script).is_file():
            raise FileNotFoundError(
                f"Missing RoboCasa evaluation env script: {env_script}"
            )
        self.task = task
        self.process = SimulatorProcess(
            [
                "bash",
                "-c",
                LAUNCH,
                "rehearsal-robocasa",
                env_script,
                str(render_device),
                str(SERVER),
            ],
            log_path=log_path,
        )
        try:
            made = self.process.call(
                "make", task=task, split=split, seed=seed, numpy_seed=numpy_seed
            )
        except BaseException:
            self.process.close()
            raise
        self.horizon = int(made["horizon"])

    def reset(
        self, *, record_path: Path | None = None, metadata: dict | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if record_path is None:
            raw = self.process.call("reset")
        else:
            Path(record_path).parent.mkdir(parents=True, exist_ok=True)
            raw = self.process.call(
                "reset", record_path=str(record_path), metadata=dict(metadata or {})
            )
        return batch_observation(raw), {
            "layout_id": raw["layout_id"],
            "style_id": raw["style_id"],
            "prompt": raw["prompt"],
        }

    def step(
        self, actions: Any, *, max_steps: int, frame_every: int = 0
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        actions = np.asarray(torch.as_tensor(actions).detach().cpu(), dtype=np.float64)
        if actions.ndim != 2 or actions.shape[1] != 12:
            raise ValueError(
                f"RoboCasa takes [K, 12] OSC actions, got {actions.shape}."
            )
        result = self.process.call(
            "step",
            actions=actions,
            max_steps=int(max_steps),
            frame_every=int(frame_every),
        )
        return batch_observation(result["observation"]), {
            "success": bool(result["success"]),
            "steps": int(result["steps"]),
            "frames": result["frames"],
        }

    def finish_episode(self, *, success: bool) -> Path | None:
        path = self.process.call("finish_episode", success=bool(success))
        return None if path is None else Path(path)

    def close(self) -> None:
        self.process.close()


class SceneMismatch(RuntimeError):
    """A restored scene differs from its recording."""


class RoboCasaSceneSimulator(SceneSimulator):
    """One simulator slot of a fixed-scene evaluation (``scene_eval.py``).

    Every episode starts in its recorded scene: the server rebuilds it from
    the scene cache and checks its RNG, MuJoCo state, layout and style
    against the scene bank; here the initial policy state is checked against
    the recorded one. With ``render="last"``, the cameras render only on the
    last step of each chunk, when the policy reads the observation.
    """

    def __init__(
        self,
        *,
        env_script: str,
        scene_cache: str,
        split: str,
        seed: int,
        numpy_seed: int,
        render: str,
        render_device: int,
        log_path: Path | None = None,
        call_timeout: float = 600.0,
    ) -> None:
        from rehearsal.embodiments.robocasa.scene_eval import (
            RENDER_MODES,
            SCENE_BANK,
            cache_index,
        )

        if not Path(env_script).is_file():
            raise FileNotFoundError(
                f"Missing RoboCasa evaluation env script: {env_script}"
            )
        if render not in RENDER_MODES:
            raise ValueError(f"Unknown render mode {render!r}.")
        self.cache = Path(scene_cache)
        self.index = cache_index(str(self.cache))
        self.bank = str(self.cache / SCENE_BANK)
        self.split, self.seed, self.numpy_seed = str(split), int(seed), int(numpy_seed)
        self.render = render
        self.process = SimulatorProcess(
            [
                "bash",
                "-c",
                LAUNCH,
                "rehearsal-robocasa",
                env_script,
                str(render_device),
                str(SERVER),
            ],
            log_path=log_path,
            call_timeout=call_timeout,
        )

    def reset_scene(
        self, episode: SceneEpisode
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        from rehearsal.embodiments.robocasa.scene_eval import scene_meta_path

        key = (episode.task, int(episode.scene))
        if key not in self.index:
            raise KeyError(
                f"The scene cache has no {episode.task} scene {episode.scene}."
            )
        meta = scene_meta_path(self.cache, *key)
        raw = self.process.call(
            "reset_scene",
            task=episode.task,
            episode=int(episode.scene),
            split=self.split,
            seed=self.seed,
            numpy_seed=self.numpy_seed,
            scene_bank=self.bank,
            scene_meta=str(meta) if meta.is_file() else None,
        )
        with np.load(self.cache / "inputs" / f"{self.index[key][0]}.npz") as recorded:
            expected = recorded["policy_states"][0]
        if not np.array_equal(np.asarray(raw["policy_state"]), expected):
            raise SceneMismatch(
                f"{episode.task} scene {episode.scene}: the initial policy state "
                "differs from the recording."
            )
        return batch_observation(raw), {
            "horizon": int(raw["horizon"]),
            "layout_id": int(raw["layout_id"]),
            "style_id": int(raw["style_id"]),
            "scene_bank_attempts": int(raw["scene_bank_attempts"]),
            "scene_meta_rebuilt": bool(raw["scene_meta_rebuilt"]),
        }

    def step(
        self, actions: Any, *, max_steps: int
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        actions = np.asarray(torch.as_tensor(actions).detach().cpu(), dtype=np.float64)
        if actions.ndim != 2 or actions.shape[1] != 12:
            raise ValueError(
                f"RoboCasa takes [K, 12] OSC actions, got {actions.shape}."
            )
        result = self.process.call(
            "step", actions=actions, max_steps=int(max_steps), render=self.render
        )
        return batch_observation(result["observation"]), {
            "success": bool(result["success"]),
            "steps": int(result["steps"]),
        }

    def close(self) -> None:
        self.process.close()
