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

"""RoboCasa simulator server, run in the RoboCasa evaluation interpreter.

Started by ``rehearsal.envs.sim_service.SimulatorProcess``; imports nothing from
REHEARSAL, so it runs with only the evaluation install's packages (robocasa,
robosuite, gymnasium, numpy). One server holds one environment.

The server calls ``np.random.seed(numpy_seed)`` before creating the environment
with ``gym.make("robocasa/<task>", split=..., seed=...)``. Subsequent ``reset()``
calls omit the seed. The server converts each 12-value OSC action with
``convert_action`` and calls ``env.step`` once per action. The gym wrapper flips
frames vertically, matching the policy and offline recordings.

``reset_scene`` instead puts the environment into a recorded rollout scene
(``scene_restore.py`` next to this file: a scene capture, or the scene bank's
RNG with retries), and ``step(render="last")`` renders the cameras only on a
chunk's last step, the observation the policy reads.

Episodes are optionally recorded with the simulator install's episode recorder
(the file ``ROBOCASA_RECORDER`` names), the source format of the RoboCasa
offline data: one HDF5 file per episode with
every pre-action observation, the policy/executed/simulator actions and the
real OSC controller's EEF targets.
"""

from __future__ import annotations

import os
import sys
import traceback
from multiprocessing.connection import Client

#: Camera name -> gym observation key.
CAMERAS = {
    "left": "video.robot0_agentview_left",
    "right": "video.robot0_agentview_right",
    "wrist": "video.robot0_eye_in_hand",
}
#: The 16-value policy state, in the policy's order.
STATE_KEYS = (
    "state.end_effector_position_relative",
    "state.end_effector_rotation_relative",
    "state.base_position",
    "state.base_rotation",
    "state.gripper_qpos",
)


class RoboCasaServer:
    def __init__(self) -> None:
        self.env = None
        self.obs = None
        self.recorder = None
        self.episode_steps = 0
        self._task: str | None = None
        self._bank = None
        self._bank_path: str | None = None

    def make(self, *, task: str, split: str, seed: int, numpy_seed: int) -> dict:
        import gymnasium as gym
        import numpy as np
        import robocasa  # noqa: F401  (registers robocasa/<task>)
        from robocasa.utils.dataset_registry_utils import get_task_horizon

        if self.env is not None:
            self.env.close()
        np.random.seed(numpy_seed)
        self.env = gym.make(f"robocasa/{task}", split=split, seed=seed)
        return {"horizon": int(get_task_horizon(task))}

    def _observation(self) -> dict:
        import numpy as np

        raw = self.env.unwrapped.env
        return {
            "images": {
                name: np.ascontiguousarray(self.obs[key])
                for name, key in CAMERAS.items()
            },
            "policy_state": np.concatenate(
                [np.asarray(self.obs[key], dtype=np.float32) for key in STATE_KEYS]
            ),
            "prompt": str(self.obs["annotation.human.task_description"]),
            "layout_id": int(raw.layout_id),
            "style_id": int(raw.style_id),
        }

    def reset(self, *, record_path: str | None = None, metadata=None) -> dict:
        if self.recorder is not None:
            self.recorder.close()
            self.recorder = None
        self.obs, _ = self.env.reset()
        self.episode_steps = 0
        if record_path is not None:
            self.recorder = _recorder_class()(
                record_path, metadata=dict(metadata or {}), env=self.env
            )
        return self._observation()

    def reset_scene(
        self,
        *,
        task: str,
        episode: int,
        split: str,
        seed: int,
        numpy_seed: int,
        scene_bank: str,
        scene_meta: str | None = None,
        max_attempts: int = 32,
    ) -> dict:
        """Put the environment into ``task``'s recorded rollout ``episode``.

        With ``scene_meta`` (the episode's scene capture) the scene is
        constructed directly; otherwise from the scene bank's RNG, retrying,
        in an environment of this task. Either way the post-reset RNG and
        MuJoCo state must equal the recording, or it raises.
        """
        import numpy as np
        from robocasa.utils.dataset_registry_utils import get_task_horizon

        restore = _scene_restore()
        if self.recorder is not None:
            self.recorder.close()
            self.recorder = None
        if self._bank is None or self._bank_path != str(scene_bank):
            self._bank = restore.SceneBank(scene_bank)
            self._bank_path = str(scene_bank)
        if scene_meta is not None:
            meta = restore.load_scene_meta(scene_meta)
            self.close()
            np.random.seed(numpy_seed)
            self.env = restore.make_recorded_env(
                task=task, split=split, seed=seed, meta=meta
            )
            self._task = task
            try:
                self._bank.check(self.env, task, episode)
                raw = self.env.unwrapped.env
                self.obs = self.env.get_observation(raw._get_observations())
            except Exception:
                self.close()
                raise
            attempts, rebuilt = 0, True
        else:
            if self.env is None or self._task != task or restore.is_recorded(self.env):
                self.make(task=task, split=split, seed=seed, numpy_seed=numpy_seed)
                self._task = task
            try:
                self.obs, attempts = self._bank.reset(
                    self.env, task, episode, max_attempts=max_attempts
                )
            except restore.SceneMismatch:
                # A reused environment can keep missing a bimodal (sink) scene;
                # a fresh one matched every recorded scene within 15 attempts.
                self.make(task=task, split=split, seed=seed, numpy_seed=numpy_seed)
                self._task = task
                self.obs, more = self._bank.reset(
                    self.env, task, episode, max_attempts=max_attempts
                )
                attempts = int(max_attempts) + more
            rebuilt = False
        self.episode_steps = 0
        observation = self._observation()
        entry = self._bank.entries[(str(task), int(episode))]
        recorded = (entry.get("layout_id"), entry.get("style_id"))
        if (observation["layout_id"], observation["style_id"]) != recorded:
            raise restore.SceneMismatch(
                f"{task} episode {episode}: layout/style "
                f"{observation['layout_id']}/{observation['style_id']} differ from "
                f"the recorded {recorded[0]}/{recorded[1]}."
            )
        return {
            **observation,
            "horizon": int(get_task_horizon(task)),
            "scene_bank_attempts": int(attempts),
            "scene_meta_rebuilt": rebuilt,
        }

    def finish_episode(self, *, success: bool) -> str | None:
        """Commit the recorded episode; return its file, if recording."""
        if self.recorder is None:
            return None
        path = self.recorder.finish(success=bool(success))
        self.recorder = None
        return str(path)

    def step(
        self,
        *,
        actions,
        max_steps: int,
        frame_every: int = 0,
        render: str = "every",
    ) -> dict:
        """Run actions in order until success or ``max_steps``; one per env step.

        ``render="last"``: the camera sensors render only the last step's
        observation (what the policy reads next); earlier steps see blank
        frames. Physics is the same, so are success and the returned
        observation.
        """
        import contextlib

        import numpy as np
        from robocasa.utils.env_utils import convert_action

        if render not in ("every", "last"):
            raise ValueError(f"Unknown render mode {render!r}.")
        if render == "last" and (self.recorder is not None or frame_every):
            raise ValueError("Recording and video frames need every step rendered.")
        rows = np.asarray(actions, dtype=np.float64)[:max_steps]
        sim = self.env.unwrapped.env.sim if render == "last" else None
        frames = []
        success = False
        steps = 0
        chunk_start = self.episode_steps
        for index, action in enumerate(rows):
            gym_action = convert_action(action)
            if self.recorder is not None:
                self.recorder.begin_step(
                    self.obs,
                    action,
                    gym_action,
                    policy_query_step=chunk_start,
                    chunk_index=index,
                )
            blank = render == "last" and index < len(rows) - 1
            with (
                _scene_restore().NoRendering(sim) if blank else contextlib.nullcontext()
            ):
                self.obs, reward, terminated, truncated, info = self.env.step(
                    gym_action
                )
            steps += 1
            self.episode_steps += 1
            success = bool(info["success"])
            if self.recorder is not None:
                self.recorder.end_step(
                    reward, bool(terminated), bool(truncated), success
                )
            if frame_every and ((steps - 1) % frame_every == 0 or success):
                frames.append(np.ascontiguousarray(self.env.render()))
            if success:
                break
        return {
            "observation": self._observation(),
            "steps": steps,
            "success": success,
            "frames": frames,
        }

    def close(self) -> None:
        if self.recorder is not None:
            self.recorder.close()
            self.recorder = None
        if self.env is not None:
            self.env.close()
            self.env = None


def _scene_restore():
    """``scene_restore.py`` next to this file (it imports nothing from REHEARSAL)."""
    module = sys.modules.get("rehearsal_robocasa_scene_restore")
    if module is None:
        import importlib.util

        path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "scene_restore.py"
        )
        spec = importlib.util.spec_from_file_location(
            "rehearsal_robocasa_scene_restore", path
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules["rehearsal_robocasa_scene_restore"] = module
        spec.loader.exec_module(module)
    return module


def _recorder_class():
    """The simulator install's episode recorder: ``RolloutRecorder`` in the file
    ``ROBOCASA_RECORDER`` names (the environment script exports it)."""
    import importlib.util

    path = os.environ["ROBOCASA_RECORDER"]
    spec = importlib.util.spec_from_file_location("rollout_recorder", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.RolloutRecorder


def serve() -> None:
    connection = Client(
        os.environ["REHEARSAL_SIM_ADDRESS"],
        family="AF_UNIX",
        authkey=bytes.fromhex(os.environ["REHEARSAL_SIM_AUTHKEY"]),
    )
    server = RoboCasaServer()
    while True:
        try:
            method, kwargs = connection.recv()
        except EOFError:
            break
        if method == "close":
            server.close()
            connection.send(("ok", None))
            break
        try:
            if method.startswith("_") or not hasattr(server, method):
                raise AttributeError(f"Unknown simulator method {method!r}")
            connection.send(("ok", getattr(server, method)(**kwargs)))
        except Exception:
            connection.send(("error", traceback.format_exc()))
    connection.close()


if __name__ == "__main__":
    serve()
    sys.exit(0)
