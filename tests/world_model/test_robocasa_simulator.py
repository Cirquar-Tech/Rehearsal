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

"""RoboCasa simulator evaluation pieces, without the robocasa-eval install.

The server's gym environment, the ``robocasa`` package and the child process
are fakes; the real simulator is only reached through ``rehearsal.cli.evaluate``.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation

from rehearsal.embodiments import get_embodiment
from rehearsal.embodiments.robocasa import sim_server
from rehearsal.embodiments.robocasa import simulator as simulator_module
from rehearsal.embodiments.robocasa.policy_observation import robocasa_policy_states
from rehearsal.embodiments.robocasa.poses import (
    native_to_policy_state,
    policy_to_native_state,
)
from rehearsal.embodiments.robocasa.saros_contract import CAMERAS
from rehearsal.envs.sim_service import SimulatorError

# --------------------------------------------------------------------------
# sim_server.RoboCasaServer with a fake gym environment
# --------------------------------------------------------------------------

STATE_WIDTHS = dict(zip(sim_server.STATE_KEYS, (3, 4, 3, 4, 2), strict=True))


def _gym_obs(step: int) -> dict:
    obs = {"annotation.human.task_description": f"prompt at {step}"}
    offset = 0
    for key, width in STATE_WIDTHS.items():
        obs[key] = np.arange(offset, offset + width, dtype=np.float64) + step
        offset += width
    for index, key in enumerate(sim_server.CAMERAS.values()):
        obs[key] = np.full((4, 6, 3), 10 * index + step % 10, dtype=np.uint8)
    return obs


class _FakeGymEnv:
    def __init__(self, success_at: int | None = None):
        self.success_at = success_at
        self.step_count = 0
        self.actions = []
        self.closed = False
        self.unwrapped = types.SimpleNamespace(
            env=types.SimpleNamespace(layout_id=np.int64(3), style_id=np.int64(11))
        )

    def reset(self):
        self.step_count = 0
        return _gym_obs(0), {}

    def step(self, action):
        self.actions.append(action)
        self.step_count += 1
        success = self.success_at is not None and self.step_count >= self.success_at
        return _gym_obs(self.step_count), 0.0, False, False, {"success": success}

    def render(self):
        return np.full((2, 2, 3), self.step_count, dtype=np.uint8)

    def close(self):
        self.closed = True


@pytest.fixture
def fake_robocasa(monkeypatch):
    """``robocasa.utils.env_utils.convert_action`` tags each converted action."""
    converted = []

    def convert_action(action):
        converted.append(np.asarray(action))
        return {"converted": np.asarray(action)}

    package = types.ModuleType("robocasa")
    utils = types.ModuleType("robocasa.utils")
    env_utils = types.ModuleType("robocasa.utils.env_utils")
    env_utils.convert_action = convert_action
    package.utils = utils
    utils.env_utils = env_utils
    monkeypatch.setitem(sys.modules, "robocasa", package)
    monkeypatch.setitem(sys.modules, "robocasa.utils", utils)
    monkeypatch.setitem(sys.modules, "robocasa.utils.env_utils", env_utils)
    return converted


def _server(env):
    server = sim_server.RoboCasaServer()
    server.env = env
    server.reset()
    return server


def test_server_observation_packs_cameras_and_states_in_policy_order():
    server = _server(_FakeGymEnv())
    raw = server._observation()
    assert set(raw["images"]) == set(sim_server.CAMERAS) == set(CAMERAS)
    for index, name in enumerate(sim_server.CAMERAS):
        assert raw["images"][name].shape == (4, 6, 3)
        assert raw["images"][name].dtype == np.uint8
        assert raw["images"][name].flags["C_CONTIGUOUS"]
        assert (raw["images"][name] == 10 * index).all()
    assert raw["policy_state"].dtype == np.float32
    np.testing.assert_array_equal(raw["policy_state"], np.arange(16))
    assert raw["prompt"] == "prompt at 0"
    assert (raw["layout_id"], raw["style_id"]) == (3, 11)
    assert type(raw["layout_id"]) is int and type(raw["style_id"]) is int
    # The result crosses a pickle boundary as plain values.
    json.dumps({key: raw[key] for key in ("prompt", "layout_id", "style_id")})


def test_server_step_runs_every_action_up_to_max_steps(fake_robocasa):
    env = _FakeGymEnv()
    server = _server(env)
    actions = np.arange(20 * 12, dtype=np.float32).reshape(20, 12)
    result = server.step(actions=actions, max_steps=7)
    assert result["steps"] == 7 and result["success"] is False
    assert env.step_count == 7
    # Actions go through convert_action in order, as float64.
    assert len(fake_robocasa) == 7
    for index, action in enumerate(fake_robocasa):
        assert action.dtype == np.float64
        np.testing.assert_array_equal(action, actions[index])
    assert all(isinstance(item, dict) for item in env.actions)
    assert result["frames"] == []
    # The observation is the one after the last executed action.
    np.testing.assert_array_equal(
        result["observation"]["policy_state"], np.arange(16) + 7
    )
    # max_steps above the chunk executes the whole chunk.
    assert server.step(actions=actions, max_steps=50)["steps"] == 20


def test_server_step_stops_at_success(fake_robocasa):
    env = _FakeGymEnv(success_at=4)
    server = _server(env)
    result = server.step(actions=np.zeros((20, 12)), max_steps=20)
    assert result["success"] is True and result["steps"] == 4
    assert env.step_count == 4 and len(fake_robocasa) == 4


def test_server_step_samples_frames_and_the_success_frame(fake_robocasa):
    server = _server(_FakeGymEnv(success_at=6))
    result = server.step(actions=np.zeros((20, 12)), max_steps=20, frame_every=2)
    # Steps 1, 3, 5 by the sampling rule, then the success frame at step 6.
    assert [int(frame[0, 0, 0]) for frame in result["frames"]] == [1, 3, 5, 6]
    server = _server(_FakeGymEnv())
    result = server.step(actions=np.zeros((9, 12)), max_steps=9, frame_every=4)
    assert [int(frame[0, 0, 0]) for frame in result["frames"]] == [1, 5, 9]


def test_server_step_frame_every_one_records_every_frame(fake_robocasa):
    server = _server(_FakeGymEnv())
    result = server.step(actions=np.zeros((5, 12)), max_steps=5, frame_every=1)
    assert [int(frame[0, 0, 0]) for frame in result["frames"]] == [1, 2, 3, 4, 5]
    # A success frame already on the sampling grid is recorded once.
    server = _server(_FakeGymEnv(success_at=5))
    result = server.step(actions=np.zeros((20, 12)), max_steps=20, frame_every=2)
    assert [int(frame[0, 0, 0]) for frame in result["frames"]] == [1, 3, 5]


def test_server_close_releases_the_environment():
    env = _FakeGymEnv()
    server = _server(env)
    server.close()
    assert env.closed and server.env is None
    server.close()


def test_sim_server_imports_nothing_from_rehearsal():
    tree = ast.parse(open(sim_server.__file__).read())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "sim_server must not use relative imports"
            imported.add(node.module)
    assert not any(name.split(".")[0] == "rehearsal" for name in imported), imported
    # Loading it alone, with an isolated path, pulls in no rehearsal module.
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('srv', {sim_server.__file__!r})\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(module)\n"
        "assert not [m for m in sys.modules if m.split('.')[0] == 'rehearsal'], sys.modules\n"
        "assert 'numpy' not in sys.modules and 'torch' not in sys.modules\n"
        "print(sorted(module.CAMERAS))\n"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        cwd="/",
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "['left', 'right', 'wrist']"


def test_sim_server_serve_rejects_unknown_and_private_methods():
    from rehearsal.envs.sim_service import SimulatorProcess

    with SimulatorProcess(
        [sys.executable, "-I", sim_server.__file__], start_timeout=60
    ) as process:
        with pytest.raises(SimulatorError, match="Unknown simulator method 'nope'"):
            process.call("nope")
        with pytest.raises(SimulatorError, match="Unknown simulator method"):
            process.call("_observation")
        # A failing request leaves the server serving; close needs no env.
        with pytest.raises(SimulatorError, match="AttributeError|TypeError"):
            process.call("reset")
        pid = process.pid
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


# --------------------------------------------------------------------------
# Native <-> policy state, batch_observation
# --------------------------------------------------------------------------


def _random_native(rng, batch):
    native = np.zeros((batch, 16))
    native[:, :3] = rng.normal(size=(batch, 3))
    native[:, 3:7] = Rotation.random(batch, random_state=rng).as_quat(canonical=True)
    native[:, 7:10] = rng.normal(size=(batch, 3))
    native[:, 10:14] = Rotation.random(batch, random_state=rng).as_quat(canonical=True)
    native[:, 14:] = rng.uniform(-0.05, 0.05, size=(batch, 2))
    return native


def _assert_states_equal(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    for start, stop in ((0, 3), (7, 10), (14, 16)):
        np.testing.assert_allclose(actual[..., start:stop], expected[..., start:stop])
    for start in (3, 10):
        # q and -q are one rotation.
        dots = np.abs(
            (actual[..., start : start + 4] * expected[..., start : start + 4]).sum(-1)
        )
        np.testing.assert_allclose(dots, 1.0, atol=1e-5)


def test_policy_to_native_inverts_native_to_policy():
    rng = np.random.default_rng(0)
    native = _random_native(rng, 64)
    policy = native_to_policy_state(native)
    back = policy_to_native_state(policy)
    assert back.dtype == np.float32 and back.shape == (64, 16)
    _assert_states_equal(back, native)
    # The grip-site and hand-body orientations differ, so the map is not trivial.
    assert not np.allclose(np.abs(policy[:, 3:7]), np.abs(native[:, 3:7]), atol=1e-3)
    # And the other way around.
    policy = native_to_policy_state(_random_native(rng, 16))
    _assert_states_equal(native_to_policy_state(policy_to_native_state(policy)), policy)


def test_policy_to_native_keeps_its_input_and_rejects_bad_states():
    policy = native_to_policy_state(_random_native(np.random.default_rng(1), 1))[0]
    original = policy.copy()
    policy_to_native_state(policy)
    np.testing.assert_array_equal(policy, original)
    for bad in (np.zeros(15), np.full(16, np.nan)):
        with pytest.raises(ValueError):
            policy_to_native_state(bad)
    degenerate = original.copy()
    degenerate[3:7] = 0
    with pytest.raises(ValueError, match="quaternion"):
        policy_to_native_state(degenerate)


def _raw_observation(policy_state):
    return {
        "images": {
            name: np.full((8, 10, 3), index, dtype=np.uint8)
            for index, name in enumerate(CAMERAS)
        },
        "policy_state": policy_state,
        "prompt": "put the bread in the basket",
        "layout_id": 1,
        "style_id": 2,
    }


def test_batch_observation_is_a_batch_of_one_with_native_states():
    policy_state = native_to_policy_state(_random_native(np.random.default_rng(2), 1))[
        0
    ].astype(np.float64)
    obs = simulator_module.batch_observation(_raw_observation(policy_state))
    assert set(obs) == {"images", "states", "task_descriptions", "extras"}
    assert set(obs["images"]) == set(CAMERAS)
    for image in obs["images"].values():
        assert image.shape == (1, 8, 10, 3) and image.dtype == torch.uint8
    assert obs["states"].shape == (1, 16) and obs["states"].dtype == torch.float32
    assert obs["task_descriptions"] == ["put the bread in the basket"]
    policy = obs["extras"]["policy_states"]
    assert policy.shape == (1, 16) and policy.dtype == torch.float32
    np.testing.assert_array_equal(policy[0].numpy(), policy_state.astype(np.float32))
    _assert_states_equal(obs["states"][0].numpy(), policy_to_native_state(policy_state))
    # The policy reads the simulator's own state, exactly.
    torch.testing.assert_close(robocasa_policy_states(obs), policy)


# --------------------------------------------------------------------------
# RoboCasaSimulator with a fake SimulatorProcess
# --------------------------------------------------------------------------


class _FakeProcess:
    instances: list = []

    def __init__(self, command, *, log_path=None, **kwargs):
        self.command = list(command)
        self.log_path = log_path
        self.calls = []
        self.closed = False
        self.fail_make = False
        _FakeProcess.instances.append(self)

    def call(self, method, **kwargs):
        self.calls.append((method, kwargs))
        if method == "make":
            if _FakeProcess.fail_next_make:
                raise SimulatorError("make failed")
            return {"horizon": 300}
        state = native_to_policy_state(np.r_[np.zeros(6), 1, np.zeros(6), 1, 0, 0])
        raw = _raw_observation(state)
        if method == "reset":
            return raw
        if method == "step":
            return {"observation": raw, "steps": 5, "success": True, "frames": ["f"]}
        if method == "finish_episode":
            return _FakeProcess.recorded_path
        raise AssertionError(method)

    def close(self):
        self.closed = True


@pytest.fixture
def fake_process(monkeypatch):
    _FakeProcess.instances = []
    _FakeProcess.fail_next_make = False
    _FakeProcess.recorded_path = None
    monkeypatch.setattr(simulator_module, "SimulatorProcess", _FakeProcess)
    return _FakeProcess


def _make(tmp_path, **kwargs):
    script = tmp_path / "env.sh"
    script.write_text("export ROBOCASA_PYTHON=python\n")
    options = {
        "task": "ArrangeTea",
        "env_script": str(script),
        "split": "target",
        "seed": 7,
        "numpy_seed": 7,
        "render_device": 3,
        "log_path": tmp_path / "sim.log",
        **kwargs,
    }
    return simulator_module.RoboCasaSimulator(**options)


def test_simulator_launch_makes_the_task_and_steps(tmp_path, fake_process):
    simulator = _make(tmp_path)
    process = fake_process.instances[0]
    assert process.command == [
        "bash",
        "-c",
        simulator_module.LAUNCH,
        "rehearsal-robocasa",
        str(tmp_path / "env.sh"),
        "3",
        str(simulator_module.SERVER),
    ]
    assert simulator_module.SERVER.name == "sim_server.py"
    assert simulator_module.SERVER.is_file()
    assert process.log_path == tmp_path / "sim.log"
    assert process.calls == [
        (
            "make",
            {"task": "ArrangeTea", "split": "target", "seed": 7, "numpy_seed": 7},
        )
    ]
    assert simulator.horizon == 300
    obs, meta = simulator.reset()
    assert meta == {
        "layout_id": 1,
        "style_id": 2,
        "prompt": "put the bread in the basket",
    }
    assert obs["states"].shape == (1, 16)
    obs, result = simulator.step(torch.ones(20, 12), max_steps=20, frame_every=2)
    assert result == {"success": True, "steps": 5, "frames": ["f"]}
    method, kwargs = process.calls[-1]
    assert method == "step"
    assert kwargs["actions"].dtype == np.float64
    assert kwargs["actions"].shape == (20, 12)
    assert (kwargs["max_steps"], kwargs["frame_every"]) == (20, 2)
    with pytest.raises(ValueError, match=r"\[K, 12\]"):
        simulator.step(torch.ones(20, 7), max_steps=20)
    with pytest.raises(ValueError, match=r"\[K, 12\]"):
        simulator.step(torch.ones(1, 20, 12), max_steps=20)
    simulator.close()
    assert process.closed


def test_simulator_requires_its_env_script(tmp_path, fake_process):
    with pytest.raises(FileNotFoundError, match="env script"):
        _make(tmp_path, env_script=str(tmp_path / "missing.sh"))
    assert fake_process.instances == []


def test_simulator_closes_the_process_when_make_fails(tmp_path, fake_process):
    fake_process.fail_next_make = True
    with pytest.raises(SimulatorError, match="make failed"):
        _make(tmp_path)
    assert fake_process.instances[0].closed


def test_launch_sources_the_script_and_pins_the_render_gpu(tmp_path):
    """The real bash launch line, with an interpreter wrapper that records its env.

    The real server then fails ``make`` (no robocasa here), which must close
    the child and surface the remote traceback.
    """
    dump = tmp_path / "env.txt"
    wrapper = tmp_path / "python-wrapper"
    wrapper.write_text(
        f'#!/bin/bash\nenv > "{dump}"\nexec "{sys.executable}" -I "$@"\n'
    )
    wrapper.chmod(0o755)
    script = tmp_path / "launch-env.sh"
    script.write_text(
        f"echo noisy setup\nexport ROBOCASA_PYTHON={wrapper}\nexport CUDA_VISIBLE_DEVICES=0\n"
    )
    with pytest.raises(SimulatorError, match="make failed") as error:
        _make(tmp_path, env_script=str(script), render_device=5)
    assert "robocasa" in str(error.value) or "gymnasium" in str(error.value)
    environment = dict(
        line.split("=", 1) for line in dump.read_text().splitlines() if "=" in line
    )
    assert environment["CUDA_VISIBLE_DEVICES"] == "5"
    assert environment["MUJOCO_EGL_DEVICE_ID"] == "5"
    assert (
        "REHEARSAL_SIM_ADDRESS" in environment
        and "REHEARSAL_SIM_AUTHKEY" in environment
    )
    # The env script's stdout is discarded; the child's own output is logged.
    assert "noisy setup" not in (tmp_path / "sim.log").read_text()


# --------------------------------------------------------------------------
# RoboCasaEmbodiment simulator hooks
# --------------------------------------------------------------------------


def _simulator_cfg(**simulator):
    return OmegaConf.create(
        {
            "offline_data": {
                "tasks": ["ArrangeTea", "ArrangeBreadBasket"],
            },
            "env": {
                "eval": {
                    "max_steps_per_rollout_epoch": 4360,
                    "simulator": {
                        "env_script": "/your/path/env.sh",
                        "split": "target",
                        "seed": 7,
                        "numpy_seed": 7,
                        "policy_seed": 0,
                        "episodes": 50,
                        "replan_steps": 20,
                        "tasks": ["ArrangeTea", "ArrangeBreadBasket"],
                        **simulator,
                    },
                }
            },
        }
    )


def test_simulator_tasks_prefer_explicit_then_recipe_tasks():
    embodiment = get_embodiment("robocasa")
    cfg = _simulator_cfg(tasks=["B", "A"])
    assert embodiment.simulator_tasks(cfg) == ["B", "A"]
    cfg.env.eval.simulator.tasks = None
    assert embodiment.simulator_tasks(cfg) == ["ArrangeTea", "ArrangeBreadBasket"]


def _schedule(cfg, num_processes=2):
    return get_embodiment("robocasa").evaluation_schedule(
        cfg, num_processes=num_processes
    )


def test_evaluation_schedule_is_a_stable_protocol():
    cfg = _simulator_cfg()
    schedule = _schedule(cfg)
    assert schedule["mode"] == "robocasa_simulator_consecutive_resets_v1"
    assert schedule["tasks"] == ["ArrangeTea", "ArrangeBreadBasket"]
    assert schedule["episodes"] == 50 and schedule["max_steps"] == 4360
    json.dumps(schedule)
    assert _schedule(_simulator_cfg()) == schedule
    # The env script path is a machine location, not the protocol.
    assert _schedule(_simulator_cfg(env_script="/your/path/other.sh")) == schedule


@pytest.mark.parametrize(
    "change",
    [
        {"episodes": 10},
        {"tasks": ["ArrangeBreadBasket", "ArrangeTea"]},
        {"tasks": ["ArrangeTea"]},
        {"seed": 8},
        {"numpy_seed": 8},
        {"policy_seed": 1},
        {"split": "pretrain"},
        {"replan_steps": 10},
    ],
)
def test_evaluation_schedule_tracks_the_protocol(change):
    base = _schedule(_simulator_cfg())
    changed = _schedule(_simulator_cfg(**change))
    assert changed != base


def test_evaluation_schedule_tracks_budget_and_partition():
    base = _schedule(_simulator_cfg())
    cfg = _simulator_cfg()
    cfg.env.eval.max_steps_per_rollout_epoch = 4400
    assert _schedule(cfg) != base
    assert _schedule(_simulator_cfg(), num_processes=1) != base


def test_make_simulator_passes_the_simulator_config(tmp_path, fake_process):
    script = tmp_path / "env.sh"
    script.write_text("")
    cfg = _simulator_cfg(env_script=str(script), seed=9, numpy_seed=4)
    simulator = get_embodiment("robocasa").make_simulator(
        cfg.env.eval.simulator,
        "ArrangeTea",
        render_device=2,
        log_path=tmp_path / "log",
    )
    assert isinstance(simulator, simulator_module.RoboCasaSimulator)
    process = fake_process.instances[0]
    assert process.command[5] == "2" and process.log_path == tmp_path / "log"
    assert process.calls[0] == (
        "make",
        {"task": "ArrangeTea", "split": "target", "seed": 9, "numpy_seed": 4},
    )


def test_embodiments_without_a_simulator_refuse():
    from rehearsal.core.embodiment import Embodiment

    realworld = get_embodiment("realworld")
    assert type(realworld).simulator_tasks is Embodiment.simulator_tasks
    with pytest.raises(ValueError, match="has no simulator"):
        realworld.simulator_tasks(OmegaConf.create({}))
    with pytest.raises(ValueError, match="has no simulator"):
        realworld.make_simulator({}, "task", render_device=0, log_path=None)


# --------------------------------------------------------------------------
# Recording: the server drives the reference recorder; the client asks for it
# --------------------------------------------------------------------------


class _FakeRecorder:
    instances: list = []

    def __init__(self, path, *, metadata, env):
        self.path = path
        self.metadata = metadata
        self.env = env
        self.events = []
        self.closed = False
        _FakeRecorder.instances.append(self)

    def begin_step(self, obs, action, gym_action, *, policy_query_step, chunk_index):
        self.events.append(
            (
                "begin",
                int(np.asarray(obs["state.base_position"])[0] - 7),
                policy_query_step,
                chunk_index,
                np.asarray(action).dtype,
                type(gym_action).__name__,
            )
        )

    def end_step(self, reward, terminated, truncated, success):
        self.events.append(("end", reward, terminated, truncated, success))

    def finish(self, *, success):
        self.events.append(("finish", success))
        return Path(self.path)

    def close(self):
        self.closed = True


@pytest.fixture
def fake_recorder(monkeypatch, fake_robocasa):
    _FakeRecorder.instances = []
    monkeypatch.setattr(sim_server, "_recorder_class", lambda: _FakeRecorder)
    return _FakeRecorder


def test_server_records_every_step_with_its_chunk_position(fake_recorder, tmp_path):
    env = _FakeGymEnv(success_at=25)
    server = sim_server.RoboCasaServer()
    server.env = env
    path = str(tmp_path / "episode_000.hdf5")
    server.reset(record_path=path, metadata={"task": "T", "episode": 0})
    (recorder,) = fake_recorder.instances
    assert recorder.path == path and recorder.env is env
    assert recorder.metadata == {"task": "T", "episode": 0}
    server.step(actions=np.zeros((20, 12)), max_steps=20)
    result = server.step(actions=np.zeros((20, 12)), max_steps=20)
    assert result["success"] and result["steps"] == 5
    begins = [event for event in recorder.events if event[0] == "begin"]
    ends = [event for event in recorder.events if event[0] == "end"]
    assert len(begins) == len(ends) == 25
    # begin before env.step (pre-action observation), end after, alternating.
    assert [event[0] for event in recorder.events] == ["begin", "end"] * 25
    # The observation recorded at step t is the one before action t.
    assert [event[1] for event in begins] == list(range(25))
    # policy_query_step is the episode step at the chunk's start.
    assert [event[2] for event in begins] == [0] * 20 + [20] * 5
    assert [event[3] for event in begins] == [*range(20), *range(5)]
    assert {event[4] for event in begins} == {np.dtype(np.float64)}
    assert {event[5] for event in begins} == {"dict"}  # the converted gym action
    assert ends[-1] == ("end", 0.0, False, False, True)
    assert all(event[4] is False for event in ends[:-1])
    assert server.finish_episode(success=True) == str(tmp_path / "episode_000.hdf5")
    assert recorder.events[-1] == ("finish", True)
    assert server.recorder is None
    # Nothing is pending any more.
    assert server.finish_episode(success=True) is None


def test_policy_query_step_restarts_with_each_episode(fake_recorder, tmp_path):
    server = sim_server.RoboCasaServer()
    server.env = _FakeGymEnv()
    server.reset(record_path=str(tmp_path / "a.hdf5"))
    server.step(actions=np.zeros((20, 12)), max_steps=7)
    server.step(actions=np.zeros((20, 12)), max_steps=3)
    first = fake_recorder.instances[0]
    assert [e[2] for e in first.events if e[0] == "begin"] == [0] * 7 + [7] * 3
    server.finish_episode(success=False)
    server.reset(record_path=str(tmp_path / "b.hdf5"))
    server.step(actions=np.zeros((20, 12)), max_steps=2)
    second = fake_recorder.instances[1]
    assert [e[2] for e in second.events if e[0] == "begin"] == [0, 0]
    assert first.metadata == {} and not first.closed


def test_reset_or_close_while_recording_discards_the_open_recorder(
    fake_recorder, tmp_path
):
    server = sim_server.RoboCasaServer()
    env = _FakeGymEnv()
    server.env = env
    server.reset(record_path=str(tmp_path / "a.hdf5"))
    server.step(actions=np.zeros((3, 12)), max_steps=3)
    first = fake_recorder.instances[0]
    # A new episode without finishing closes (never commits) the old one.
    server.reset()
    assert first.closed and ("finish", False) not in first.events
    assert server.recorder is None
    assert server.finish_episode(success=False) is None
    server.reset(record_path=str(tmp_path / "b.hdf5"))
    second = fake_recorder.instances[1]
    server.close()
    assert second.closed and env.closed and server.recorder is None


def test_unrecorded_episodes_never_load_the_recorder(monkeypatch, fake_robocasa):
    monkeypatch.setattr(
        sim_server, "_recorder_class", lambda: pytest.fail("recorder loaded")
    )
    server = _server(_FakeGymEnv())
    server.step(actions=np.zeros((4, 12)), max_steps=4)
    assert server.finish_episode(success=True) is None


def test_recorder_class_is_loaded_from_the_file_the_install_names(
    tmp_path, monkeypatch
):
    module = tmp_path / "recorder.py"
    module.write_text("class RolloutRecorder:\n    marker = 'install'\n")
    monkeypatch.setenv("ROBOCASA_RECORDER", str(module))
    assert sim_server._recorder_class().marker == "install"


def test_simulator_reset_records_into_a_new_directory(tmp_path, fake_process):
    simulator = _make(tmp_path)
    process = fake_process.instances[0]
    path = tmp_path / "recordings/TaskA/episode_000.hdf5"
    simulator.reset(record_path=path, metadata={"episode": 0, "task": "TaskA"})
    assert path.parent.is_dir() and not path.exists()
    assert process.calls[-1] == (
        "reset",
        {"record_path": str(path), "metadata": {"episode": 0, "task": "TaskA"}},
    )
    simulator.reset()
    assert process.calls[-1] == ("reset", {})
    fake_process.recorded_path = str(path)
    assert simulator.finish_episode(success=True) == path
    assert process.calls[-1] == ("finish_episode", {"success": True})
    fake_process.recorded_path = None
    assert simulator.finish_episode(success=False) is None


def test_base_simulator_records_nothing():
    from rehearsal.core.embodiment import Simulator

    class Plain(Simulator):
        horizon = 1

        def reset(self, *, record_path=None, metadata=None):
            return {}, {}

        def step(self, actions, *, max_steps, frame_every=0):
            return {}, {}

        def close(self):
            pass

    assert Plain().finish_episode(success=True) is None
