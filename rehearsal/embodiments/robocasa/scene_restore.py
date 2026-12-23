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

"""Rebuild a recorded RoboCasa scene exactly; skip camera rendering.

Imported by ``sim_server.py`` in the RoboCasa evaluation interpreter: it
imports nothing from REHEARSAL, only robocasa, robosuite, mujoco and numpy.

A scene is a recorded rollout episode of rubric_data (``original_episode_id``
0..49 per task), identified by the scene bank's pre-reset scene RNG and its
post-reset RNG and MuJoCo state. Two ways back to it, both accepting only the
recorded post-reset RNG and MuJoCo state:

- a scene capture (:func:`load_scene_meta`): build the task's Python fixtures
  and controllers, compile the captured robosuite XML once, then install the
  captured integration state, RNG and Python attributes
  (:func:`make_recorded_env`);
- the scene bank alone: set the scene RNG and ``reset()``; some kitchens
  rebuild one of two scenes from the same RNG, so it retries
  (:meth:`SceneBank.reset`).
"""

from __future__ import annotations

import base64
import copy
import gzip
import json
import pickle
from pathlib import Path

#: Format tag of a scene bank captured from the RoboCasa simulator.
SCENE_BANK_FORMAT = "robocasa_scene_bank_v1"
#: Scene captures :func:`make_recorded_env` reads.
SCENE_META_FORMATS = frozenset(
    {"robocasa_scene_meta_v1", "robocasa_scene_meta_trial_v2"}
)
_MISSING = object()


class SceneMismatch(RuntimeError):
    """No reset reproduced the recorded scene."""


class SceneBank:
    """Recorded pre-reset scene RNG and post-reset MuJoCo state per episode."""

    def __init__(self, path: str | Path) -> None:
        with gzip.open(path, "rt") as handle:
            document = json.load(handle)
        if document.get("format") != SCENE_BANK_FORMAT:
            raise ValueError(
                f"{path} is not a {SCENE_BANK_FORMAT} scene bank: "
                f"{document.get('format')!r}"
            )
        self.entries = {
            (str(entry["task"]), int(entry["episode"])): entry
            for entry in document["episodes"]
        }

    def _entry(self, task: str, episode: int) -> dict:
        entry = self.entries.get((str(task), int(episode)))
        if entry is None:
            raise KeyError(f"The scene bank has no {task} episode {episode}.")
        return entry

    def matches(self, env, task: str, episode: int) -> bool:
        import numpy as np

        entry = self._entry(task, episode)
        raw = env.unwrapped.env
        reference = np.frombuffer(
            base64.b64decode(entry["sim_state_b64"]), dtype=np.float64
        )
        state = raw.sim.get_state().flatten()
        return (
            raw.rng.bit_generator.state["state"]["state"] == entry["target_rng_state"]
            and state.shape == reference.shape
            and bool(np.array_equal(state, reference))
        )

    def reset(self, env, task: str, episode: int, *, max_attempts: int):
        """Reset ``env`` into the recorded scene; return its observation and attempts."""
        entry = self._entry(task, episode)
        raw = env.unwrapped.env
        for attempt in range(1, int(max_attempts) + 1):
            raw.rng.bit_generator.state = entry["pre_reset_rng"]
            obs, _ = env.reset()
            if self.matches(env, task, episode):
                return obs, attempt
        raise SceneMismatch(
            f"{task} episode {episode}: no reset matched the recording in "
            f"{max_attempts} attempts."
        )

    def check(self, env, task: str, episode: int) -> None:
        """Reject a restored scene that does not equal the recording."""
        if not self.matches(env, task, episode):
            raise SceneMismatch(
                f"{task} episode {episode}: the restored scene does not match "
                "the recording."
            )


class _RecordedScene:
    """Task mixin: compile the captured MJCF on the first, normal gym reset.

    The kitchen builds its Python fixtures and controllers as usual; its
    simulation is initialized from the captured robosuite XML, then its saved
    state is installed before observations are returned. No installed class
    or factory is patched; only this private derived task uses the hook.
    """

    def __init__(self, *args, recorded_scene: dict, **kwargs) -> None:
        self._recorded_scene = recorded_scene
        super().__init__(*args, **kwargs)
        self.set_ep_meta(copy.deepcopy(recorded_scene["ep_meta"]))

    def _initialize_sim(self, xml_string=None):
        super()._initialize_sim(xml_string=self._recorded_scene["xml"])

    @property
    def placement_initializer(self):
        return self._recorded_placement_initializer

    @placement_initializer.setter
    def placement_initializer(self, sampler):
        # The kitchen still samples object placements while creating its
        # Python objects; the captured XML and state replace them. Validating
        # random poses can loop forever for recorded clutter (OpenCabinet
        # episode 19), so this instance's temporary samplers skip it.
        if sampler is not None:
            for child in sampler.samplers.values():
                child.ensure_object_boundary_in_range = False
                child.ensure_valid_placement = False
        self._recorded_placement_initializer = sampler


def is_recorded(env) -> bool:
    return isinstance(env.unwrapped.env, _RecordedScene)


def make_recorded_env(*, task: str, split: str, seed: int, meta: dict):
    """Construct a gym environment directly in the captured episode's scene."""
    from robocasa.wrappers.gym_wrapper import RoboCasaGymEnv
    from robosuite.environments.base import REGISTERED_ENVS

    name = f"RehearsalRecorded{task}"
    if name not in REGISTERED_ENVS:
        # robosuite's EnvMeta registers the derived task under its own name.
        type(name, (_RecordedScene, REGISTERED_ENVS[task]), {})
    env = RoboCasaGymEnv(env_name=name, split=split, seed=seed, recorded_scene=meta)
    raw = env.unwrapped.env
    apply_state(raw, meta)
    # The gym constructor probes observations to define its spaces, which
    # advances the sensors' sampling clocks. Start the cycle an ordinary reset
    # starts: clear, then sample once.
    raw._obs_cache = {}
    for observable in raw._observables.values():
        observable.reset()
    raw._get_observations(force_update=True)
    return env


def load_scene_meta(path: str | Path) -> dict:
    with gzip.open(path, "rb") as handle:
        document = pickle.load(handle)
    if document.get("format") not in SCENE_META_FORMATS:
        raise ValueError(f"{path} is not a scene capture: {document.get('format')!r}.")
    return document


def _holders(raw) -> dict:
    """The Python objects whose plain attributes carry an episode's state."""
    holders = {"env": raw}
    for name, fixture in raw.fixtures.items():
        holders[f"fixture:{name}"] = fixture
    for index, robot in enumerate(raw.robots):
        holders[f"robot{index}"] = robot
        composite = getattr(robot, "composite_controller", None)
        if composite is not None:
            holders[f"robot{index}:controller"] = composite
            for part, controller in getattr(composite, "part_controllers", {}).items():
                holders[f"robot{index}:controller:{part}"] = controller
        for arm, gripper in (getattr(robot, "gripper", None) or {}).items():
            holders[f"robot{index}:gripper:{arm}"] = gripper
    return holders


def _mujoco(raw):
    return (
        getattr(raw.sim.model, "_model", raw.sim.model),
        getattr(raw.sim.data, "_data", raw.sim.data),
    )


def set_physics(raw, state) -> None:
    """Restore the integration state, with derived quantities for the controllers.

    ``mj_forward`` recomputes positions, contacts and Jacobians but also
    stores its own constraint solution as the next warm start, so the saved
    state is set once more: the next solve starts where the recorded one did.
    Without that, contact-rich scenes drift (WashLettuce 3.25 mm in 40 steps).
    """
    import mujoco

    model, data = _mujoco(raw)
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    mujoco.mj_setState(model, data, state, spec)
    mujoco.mj_forward(model, data)
    mujoco.mj_setState(model, data, state, spec)


def apply_state(raw, captured: dict) -> None:
    """Install a capture's physics, scene RNG and Python attributes."""
    set_physics(raw, captured["physics"])
    raw.rng.bit_generator.state = copy.deepcopy(captured["rng"])
    holders = _holders(raw)
    for holder, attributes in captured["python"].items():
        if holder not in holders:
            raise KeyError(f"The capture names {holder!r}, which this scene lacks.")
        for key, value in attributes.items():
            setattr(holders[holder], key, copy.deepcopy(value))


def _blank_render(*, width, height, depth=False, **_):
    """``MjSim.render`` stand-in: blank frames of the requested size."""
    import numpy as np

    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    return (rgb, np.zeros((height, width), dtype=np.float32)) if depth else rgb


class NoRendering:
    """Answer the camera sensors' ``sim.render`` with blank frames.

    Physics is untouched. Disabling the camera observables instead would not
    work: robosuite's ``set_enabled`` resets an observable's sampling clock,
    after which re-enabled cameras return zero images on most steps.
    """

    def __init__(self, sim) -> None:
        self.sim = sim
        self.saved = _MISSING

    def __enter__(self) -> None:
        self.saved = self.sim.__dict__.get("render", _MISSING)
        self.sim.render = _blank_render

    def __exit__(self, *exc_info) -> None:
        if self.saved is _MISSING:
            del self.sim.render
        else:
            self.sim.render = self.saved
