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

"""Fixed-scene RoboCasa evaluation without the robocasa-eval install: the
scene plan of a fake scene cache, the server's scene reset and chunk
rendering with fake environments, and the scene simulator slot."""

from __future__ import annotations

import gzip
import json
import subprocess
import sys
import types

import numpy as np
import pytest
from omegaconf import OmegaConf

from rehearsal.core.embodiment import SceneEpisode
from rehearsal.embodiments import get_embodiment
from rehearsal.embodiments.robocasa import scene_restore, sim_server
from rehearsal.embodiments.robocasa import simulator as simulator_module
from rehearsal.embodiments.robocasa.poses import native_to_policy_state
from rehearsal.embodiments.robocasa.scene_eval import episode_seed, scene_plan

# --------------------------------------------------------------------------
# The scene plan
# --------------------------------------------------------------------------

LENGTHS = {("A", 0): 50, ("A", 1): 300, ("A", 2): 10, ("B", 0): 200, ("B", 1): 300}


def make_cache(root, lengths=LENGTHS):
    (root / "inputs").mkdir(parents=True)
    plan = {
        str(index): {"task": task, "episode": scene, "length": length}
        for index, ((task, scene), length) in enumerate(sorted(lengths.items()))
    }
    (root / "inputs/plan.json").write_text(json.dumps(plan))
    with gzip.open(root / "scene_bank.json.gz", "wt") as stream:
        json.dump({"format": "robocasa_scene_bank_v1", "episodes": []}, stream)
    return root


def sim_cfg(cache, **simulator):
    return OmegaConf.create(
        {
            "actor": {"model": {"num_steps": 5}},
            "env": {
                "eval": {
                    "simulator": {
                        "scene_cache": str(cache),
                        "scenes_per_task": 2,
                        "slots_per_gpu": 8,
                        "episode_attempts": 3,
                        "render": "last",
                        "split": "target",
                        "seed": 7,
                        "numpy_seed": 7,
                        "replan_steps": 20,
                        "env_script": "/your/path/env.sh",
                        **simulator,
                    }
                }
            },
        }
    )


def test_episode_seed_is_stable_across_task_order_and_distinct_by_scene():
    first = episode_seed("A", 0)
    assert 0 <= first < 2**32
    assert first != episode_seed("A", 1)
    assert first != episode_seed("B", 0)
    assert first == episode_seed("A", 0)


def test_the_plan_runs_each_task_s_first_scenes_longest_first(tmp_path):
    cache = make_cache(tmp_path / "cache")
    plan = scene_plan(sim_cfg(cache), ["A", "B"])
    assert [(e.task, e.scene) for e in plan.episodes] == [
        ("A", 1),
        ("B", 1),
        ("B", 0),
        ("A", 0),
    ]
    assert all(e.seed == episode_seed(e.task, e.scene) for e in plan.episodes)
    assert (plan.replan_steps, plan.slots_per_gpu, plan.attempts) == (20, 8, 3)
    assert plan.identity["scenes_per_task"] == 2 and plan.identity["flow_steps"] == 5
    assert plan.identity["seed_rule"] == "task_scene_seed_sequence_v1"


def test_the_identity_tracks_the_protocol_not_the_execution(tmp_path):
    cache = make_cache(tmp_path / "cache")
    base = scene_plan(sim_cfg(cache), ["A", "B"]).identity
    same = scene_plan(
        sim_cfg(cache, slots_per_gpu=2, render="every", episode_attempts=1), ["A", "B"]
    )
    assert same.identity == base
    assert scene_plan(sim_cfg(cache, scenes_per_task=1), ["A", "B"]).identity != base
    assert scene_plan(sim_cfg(cache, seed=8), ["A", "B"]).identity != base
    assert scene_plan(sim_cfg(cache), ["B", "A"]).identity != base


def test_the_plan_rejects_missing_scenes_and_bad_settings(tmp_path):
    cache = make_cache(tmp_path / "cache")
    with pytest.raises(ValueError, match="lacks 1 scenes"):
        scene_plan(sim_cfg(cache, scenes_per_task=3), ["A", "B"])
    with pytest.raises(ValueError, match="render"):
        scene_plan(sim_cfg(cache, render="sometimes"), ["A"])
    with pytest.raises(FileNotFoundError, match="not a RoboCasa scene cache"):
        scene_plan(sim_cfg(tmp_path / "nowhere"), ["A"])


# --------------------------------------------------------------------------
# The server: scene reset and chunk rendering
# --------------------------------------------------------------------------

STATE_WIDTHS = dict(zip(sim_server.STATE_KEYS, (3, 4, 3, 4, 2), strict=True))


def _gym_obs(step):
    obs = {"annotation.human.task_description": "prompt"}
    offset = 0
    for key, width in STATE_WIDTHS.items():
        obs[key] = np.arange(offset, offset + width, dtype=np.float64) + step
        offset += width
    for key in sim_server.CAMERAS.values():
        obs[key] = np.full((4, 6, 3), step % 10, dtype=np.uint8)
    return obs


class _Sim:
    def render(self, *, width, height, depth=False, camera_name=None):
        return np.ones((height, width, 3), dtype=np.uint8)


class _FakeGymEnv:
    def __init__(self, success_at=None, layout=3, style=11):
        self.success_at = success_at
        self.step_count = 0
        self.rendered = []
        self.sim = _Sim()
        self.unwrapped = types.SimpleNamespace(
            env=types.SimpleNamespace(
                layout_id=layout,
                style_id=style,
                sim=self.sim,
                _get_observations=lambda: {"raw": True},
            )
        )

    def reset(self):
        self.step_count = 0
        return _gym_obs(0), {}

    def step(self, action):
        self.step_count += 1
        # What the camera sensors would read this step.
        frame = self.sim.render(width=2, height=2)
        self.rendered.append(int(frame.max()))
        success = self.success_at is not None and self.step_count >= self.success_at
        return _gym_obs(self.step_count), 0.0, False, False, {"success": success}

    def get_observation(self, raw):
        return _gym_obs(0)

    def close(self):
        pass


@pytest.fixture
def fake_robocasa(monkeypatch):
    package = types.ModuleType("robocasa")
    utils = types.ModuleType("robocasa.utils")
    env_utils = types.ModuleType("robocasa.utils.env_utils")
    env_utils.convert_action = lambda action: np.asarray(action)
    registry = types.ModuleType("robocasa.utils.dataset_registry_utils")
    registry.get_task_horizon = lambda task: 500
    package.utils = utils
    utils.env_utils = env_utils
    utils.dataset_registry_utils = registry
    for name, module in {
        "robocasa": package,
        "robocasa.utils": utils,
        "robocasa.utils.env_utils": env_utils,
        "robocasa.utils.dataset_registry_utils": registry,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)


def _server(env):
    server = sim_server.RoboCasaServer()
    server.env = env
    server.reset()
    return server


@pytest.mark.parametrize(
    ("render", "expected"), [("every", [1, 1, 1, 1]), ("last", [0, 0, 0, 1])]
)
def test_render_last_renders_only_the_chunk_s_last_step(
    fake_robocasa, render, expected
):
    env = _FakeGymEnv()
    server = _server(env)
    result = server.step(actions=np.zeros((6, 12)), max_steps=4, render=render)
    assert result["steps"] == 4 and env.rendered == expected
    # The simulator's own render is back.
    assert "render" not in vars(env.sim)
    assert env.sim.render(width=1, height=1).max() == 1


def test_render_last_never_mixes_with_recording_or_video(fake_robocasa):
    server = _server(_FakeGymEnv())
    with pytest.raises(ValueError, match="every step rendered"):
        server.step(
            actions=np.zeros((2, 12)), max_steps=2, frame_every=1, render="last"
        )
    with pytest.raises(ValueError, match="Unknown render mode"):
        server.step(actions=np.zeros((2, 12)), max_steps=2, render="none")


def test_no_rendering_restores_an_instance_render():
    sim = types.SimpleNamespace(render=lambda **kw: "real")
    with scene_restore.NoRendering(sim):
        rgb, depth = sim.render(width=3, height=2, depth=True)
        assert rgb.shape == (2, 3, 3) and depth.shape == (2, 3) and not rgb.any()
    assert sim.render() == "real"


class _FakeBank:
    """Scene bank whose reset matches on attempt ``match_at`` (None: never)."""

    def __init__(self, path, match_at=1, layout=3, style=11):
        self.path = path
        self.match_at = match_at
        self.entries = {("T", 4): {"layout_id": layout, "style_id": style}}
        self.checked = []

    def reset(self, env, task, episode, *, max_attempts):
        if self.match_at is None or self.match_at > max_attempts:
            raise _Restore.SceneMismatch("no match")
        obs, _ = env.reset()
        return obs, self.match_at

    def check(self, env, task, episode):
        self.checked.append((task, episode))


class _Restore:
    class SceneMismatch(RuntimeError):
        pass

    def __init__(self, bank_kwargs=None):
        self.bank_kwargs = bank_kwargs or {}
        self.made = []

    def SceneBank(self, path):  # noqa: N802 (the module's class)
        self.bank = _FakeBank(path, **self.bank_kwargs)
        return self.bank

    def load_scene_meta(self, path):
        return {"path": path}

    def make_recorded_env(self, *, task, split, seed, meta):
        self.made.append((task, split, seed, meta["path"]))
        env = _FakeGymEnv()
        env.recorded = True
        return env

    def is_recorded(self, env):
        return getattr(env, "recorded", False)


def _reset(server, **kwargs):
    return server.reset_scene(
        task="T",
        episode=4,
        split="target",
        seed=7,
        numpy_seed=7,
        scene_bank="/your/path/bank.json.gz",
        **kwargs,
    )


def test_reset_scene_builds_a_captured_scene_and_checks_it(fake_robocasa, monkeypatch):
    restore = _Restore()
    monkeypatch.setattr(sim_server, "_scene_restore", lambda: restore)
    server = sim_server.RoboCasaServer()
    result = _reset(server, scene_meta="/your/path/meta.pkl.gz")
    assert restore.made == [("T", "target", 7, "/your/path/meta.pkl.gz")]
    assert restore.bank.checked == [("T", 4)]
    assert result["horizon"] == 500 and result["scene_meta_rebuilt"]
    assert result["scene_bank_attempts"] == 0
    assert (result["layout_id"], result["style_id"]) == (3, 11)


def test_reset_scene_without_a_capture_replays_the_scene_rng(
    fake_robocasa, monkeypatch
):
    restore = _Restore({"match_at": 3})
    monkeypatch.setattr(sim_server, "_scene_restore", lambda: restore)
    made = []

    def make(self, **kwargs):
        made.append(kwargs["task"])
        self.env = _FakeGymEnv()
        return {"horizon": 500}

    monkeypatch.setattr(sim_server.RoboCasaServer, "make", make)
    server = sim_server.RoboCasaServer()
    result = _reset(server)
    assert made == ["T"] and result["scene_bank_attempts"] == 3
    assert not result["scene_meta_rebuilt"]
    # The same task reuses its environment.
    _reset(server)
    assert made == ["T"]


def test_reset_scene_rejects_another_layout(fake_robocasa, monkeypatch):
    restore = _Restore({"layout": 9})
    monkeypatch.setattr(sim_server, "_scene_restore", lambda: restore)
    with pytest.raises(_Restore.SceneMismatch, match="layout/style 3/11"):
        _reset(sim_server.RoboCasaServer(), scene_meta="/your/path/meta.pkl.gz")


def test_scene_restore_imports_nothing_from_rehearsal():
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('srv', {sim_server.__file__!r})\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(module)\n"
        "restore = module._scene_restore()\n"
        "assert restore.SceneBank and restore.NoRendering\n"
        "assert not [m for m in sys.modules if m.split('.')[0] == 'rehearsal'], sys.modules\n"
        "assert 'numpy' not in sys.modules and 'torch' not in sys.modules\n"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        cwd="/",
        check=False,
    )
    assert result.returncode == 0, result.stderr


# --------------------------------------------------------------------------
# The scene simulator slot
# --------------------------------------------------------------------------

STATE = native_to_policy_state(np.r_[np.zeros(6), 1, np.zeros(6), 1, 0, 0])


class _FakeProcess:
    instances: list = []

    def __init__(self, command, *, log_path=None, call_timeout=None, **kwargs):
        self.command, self.log_path, self.call_timeout = command, log_path, call_timeout
        self.calls = []
        _FakeProcess.instances.append(self)

    def call(self, method, **kwargs):
        self.calls.append((method, kwargs))
        raw = {
            "images": {
                name: np.zeros((4, 4, 3), np.uint8)
                for name in ("left", "right", "wrist")
            },
            "policy_state": STATE.astype(np.float32),
            "prompt": "p",
            "layout_id": 3,
            "style_id": 11,
        }
        if method == "reset_scene":
            return {
                **raw,
                "horizon": 400,
                "scene_bank_attempts": 0,
                "scene_meta_rebuilt": True,
            }
        if method == "step":
            return {"observation": raw, "steps": 20, "success": False, "frames": []}
        raise AssertionError(method)

    def close(self):
        pass


def make_slot(tmp_path, monkeypatch, recorded_state=STATE):
    monkeypatch.setattr(simulator_module, "SimulatorProcess", _FakeProcess)
    _FakeProcess.instances = []
    cache = make_cache(tmp_path / "cache", {("T", 0): 10, ("T", 1): 10})
    for index in (0, 1):
        np.savez(
            cache / "inputs" / f"{index}.npz",
            policy_states=np.stack([recorded_state, recorded_state + 1]).astype(
                np.float32
            ),
        )
    (cache / "scene_meta/T").mkdir(parents=True)
    (cache / "scene_meta/T/1.pkl.gz").write_bytes(b"")
    script = tmp_path / "env.sh"
    script.write_text("")
    slot = simulator_module.RoboCasaSceneSimulator(
        env_script=str(script),
        scene_cache=str(cache),
        split="target",
        seed=7,
        numpy_seed=7,
        render="last",
        render_device=2,
        log_path=tmp_path / "slot.log",
    )
    return slot, _FakeProcess.instances[0], cache


def test_the_slot_resets_recorded_scenes_and_steps_with_its_render_mode(
    tmp_path, monkeypatch
):
    slot, process, cache = make_slot(tmp_path, monkeypatch)
    assert process.command[5] == "2" and process.call_timeout == 600.0
    observation, meta = slot.reset_scene(SceneEpisode("T", 1, seed=5))
    method, kwargs = process.calls[0]
    assert method == "reset_scene" and kwargs["task"] == "T" and kwargs["episode"] == 1
    assert kwargs["scene_meta"] == str(cache / "scene_meta/T/1.pkl.gz")
    assert kwargs["scene_bank"] == str(cache / "scene_bank.json.gz")
    assert meta == {
        "horizon": 400,
        "layout_id": 3,
        "style_id": 11,
        "scene_bank_attempts": 0,
        "scene_meta_rebuilt": True,
    }
    assert observation["states"].shape == (1, 16)
    # Scene 0 has no capture: the server replays the scene bank instead.
    slot.reset_scene(SceneEpisode("T", 0, seed=5))
    assert process.calls[1][1]["scene_meta"] is None
    _, info = slot.step(np.zeros((20, 12)), max_steps=20)
    assert process.calls[2] == (
        "step",
        {"actions": process.calls[2][1]["actions"], "max_steps": 20, "render": "last"},
    )
    assert info == {"success": False, "steps": 20}
    with pytest.raises(KeyError, match="no T scene 7"):
        slot.reset_scene(SceneEpisode("T", 7, seed=5))


def test_the_slot_rejects_a_scene_whose_policy_state_differs(tmp_path, monkeypatch):
    slot, _, _ = make_slot(tmp_path, monkeypatch, recorded_state=STATE + 1e-6)
    with pytest.raises(simulator_module.SceneMismatch, match="initial policy state"):
        slot.reset_scene(SceneEpisode("T", 0, seed=5))


def test_the_embodiment_builds_the_plan_and_slots(tmp_path, monkeypatch):
    embodiment = get_embodiment("robocasa")
    cache = make_cache(tmp_path / "cache")
    cfg = sim_cfg(cache, tasks=["A", "B"])
    assert len(embodiment.scene_plan(cfg).episodes) == 4
    monkeypatch.setattr(simulator_module, "SimulatorProcess", _FakeProcess)
    script = tmp_path / "env.sh"
    script.write_text("")
    cfg.env.eval.simulator.env_script = str(script)
    slot = embodiment.make_scene_simulator(
        cfg.env.eval.simulator, render_device=1, log_path=None
    )
    assert slot.render == "last" and slot.split == "target"
