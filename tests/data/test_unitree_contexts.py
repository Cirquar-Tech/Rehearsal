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

"""Unitree G1-D archives, row-aligned commands and past-only context windows."""

import io
import json

import h5py
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from PIL import Image

from rehearsal.data.anchors import SUBTASK
from rehearsal.embodiments.unitree.actions import policy_actions
from rehearsal.embodiments.unitree.config import validate_unitree_offline_cfg
from rehearsal.embodiments.unitree.contexts import UnitreeOfflineContextDataset
from rehearsal.embodiments.unitree.embodiment import CAMERAS


def _config(root, **changes):
    return {
        "root": str(root),
        "tasks": ["collect_cup"],
        "image_size": [4, 6],
        "sampling": "uniform_anchors",
        "anchor_stride": 4,
        "windows_path": None,
        "cache_size": 2,
        **changes,
    }


def _record(root, task):
    directory = root / f"{task}_clean"
    (directory / "episodes").mkdir(parents=True)
    path = directory / "episodes" / "episode-1.h5"
    frames = 10
    episode = {"path": "episodes/episode-1.h5", "success": True, "frame_count": frames}
    (directory / "manifest.json").write_text(
        json.dumps({"task": task, "episodes": [episode]})
    )
    rows = np.arange(frames, dtype=np.float64)[:, None] * 100
    states = rows + np.arange(20)
    commands = rows + np.arange(21) + 40
    with h5py.File(path, "w") as h:
        h.attrs["task_text"] = "把桌上的杯子收好。"
        h.attrs["frequency"] = 20
        h.attrs["num_frames"] = frames
        h["source_valid"] = np.ones((frames, 4))
        h["joint_states"] = states[:, :14]
        h["gripper_state"] = states[:, 14:16]
        h["lift_height"] = states[:, 16]
        h["waist_state"] = states[:, 17:19]
        h["waist_pitch_velocity"] = states[:, 19]
        h["actions"] = commands[:, :14]
        h["gripper_action"] = commands[:, 14:16]
        h["agv_cmd"] = commands[:, 16:19]
        h["waist_pitch_action"] = commands[:, 19]
        h["waist_pitch_action_velocity"] = commands[:, 20]
        cameras = h.create_group("cameras")
        for view, name in enumerate(CAMERAS):
            images = cameras.create_dataset(
                name, (frames,), dtype=h5py.vlen_dtype(np.uint8)
            )
            for i in range(frames):
                data = io.BytesIO()
                Image.new("RGB", (12, 8), color=(i, view, 123)).save(data, "PNG")
                images[i] = np.frombuffer(data.getvalue(), dtype=np.uint8)
    return path


def _dataset(root, **changes):
    return UnitreeOfflineContextDataset(
        _config(root, **changes), context_length=3, rollout_steps=4
    )


def test_context_keeps_only_real_history_in_the_training_layout(tmp_path):
    path = _record(tmp_path, "collect_cup")
    with h5py.File(path, "r+") as h:
        # Only the waist setpoint at the anchor survives into the rollout.
        for key in (
            "actions",
            "gripper_action",
            "agv_cmd",
            "waist_pitch_action_velocity",
        ):
            h[key][4] = np.nan
        h["waist_pitch_action"][5] = np.nan
        h["cameras/head_left"][5] = np.zeros(1, dtype=np.uint8)
    dataset = _dataset(tmp_path)
    assert [ref.key for ref in dataset.anchor_refs()] == [
        "collect_cup/episode-1@0",
        "collect_cup/episode-1@4",
    ]
    first = dataset[0]
    assert len(first.condition_observations) == 1
    assert first.condition_actions == []
    assert first.metadata["unitree_recorded_commands"].shape == (0, 21)
    assert first.metadata["unitree_waist_pitch_target"] == 59
    context = dataset[1]
    assert context.task_description == "把桌上的杯子收好。"
    assert context.metadata["episode_elapsed_steps"] == 4
    assert context.metadata["episode_horizon"]["max_episode_steps"] == 10
    expected = torch.arange(21, dtype=torch.float32)[None] + torch.tensor(
        [[240], [340]]
    )
    torch.testing.assert_close(context.metadata["unitree_recorded_commands"], expected)
    assert context.metadata["unitree_waist_pitch_target"] == 459
    lift = torch.tensor([216.0, 316.0])
    actions = torch.stack(context.condition_actions)
    torch.testing.assert_close(actions, policy_actions(expected, lift))
    torch.testing.assert_close(actions[:, -1], lift)
    assert len(context.condition_observations) == 3
    for i, observation in enumerate(context.condition_observations, start=2):
        torch.testing.assert_close(
            observation["states"], torch.arange(20, dtype=torch.float32)[None] + i * 100
        )
        for view, camera in enumerate(CAMERAS):
            pixels = observation["images"][camera]
            assert pixels.shape == (1, 4, 6, 3)
            assert pixels[0, 0, 0].tolist() == [i, view, 123]
    context.metadata["step_count"] = 20
    assert dataset[1].metadata["step_count"] == 0
    assert dataset.identity != _dataset(tmp_path, anchor_stride=1).identity
    dataset.close()


def test_window_keys_include_the_task_and_require_a_full_rollout(tmp_path):
    for task in ("collect_cup", "store_pen"):
        _record(tmp_path, task)
    subtask = {"key": "pick", "goal": "Pick it up."}
    window = {"frame": 5, "subtask": subtask}
    episodes = {
        "collect_cup/episode-1": {"windows": [window, {**window, "frame": 6}]},
        "store_pen/episode-1": {"windows": [window]},
        "other/episode-1": {"windows": [window]},
    }
    windows = tmp_path / "windows.json"
    windows.write_text(json.dumps({"episodes": episodes}))
    dataset = _dataset(
        tmp_path,
        tasks=["store_pen", "collect_cup"],
        sampling="windows",
        windows_path=str(windows),
    )
    assert dataset.summary()["task_anchor_counts"] == {"store_pen": 1, "collect_cup": 1}
    assert dataset.excluded_incomplete_windows == dataset.unselected_windows == 1
    assert [ref.key for ref in dataset.anchor_refs()] == [
        "store_pen/episode-1@5",
        "collect_cup/episode-1@5",
    ]
    assert dataset.anchor_refs()[0].attrs["subtask"] == "pick"
    assert dataset[0].metadata[SUBTASK] == subtask


def test_missing_feedback_and_invalid_recorded_commands(tmp_path):
    path = _record(tmp_path, "collect_cup")
    with h5py.File(path, "r+") as h:
        h["source_valid"][0, 3] = 0
        h["waist_pitch_velocity"][0] = np.nan
        h["gripper_action"][3, 0] = np.nan
    dataset = _dataset(tmp_path)
    state = dataset[0].condition_observations[0]["states"]
    assert state[0, 16:].tolist() == [0, 17, 18, 0]
    with pytest.raises(ValueError, match="recorded commands"):
        dataset[1]


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"tasks": ["store_pen", "store_pen"]}, "tasks"),
        ({"tasks": ["store_pen_clean"]}, "tasks"),
        ({"image_size": [4, 0]}, "image_size"),
        ({"anchor_stride": 0}, "anchor_stride"),
        ({"sampling": "windows"}, "windows_path"),
    ],
)
def test_offline_recipe_is_validated(tmp_path, changes, match):
    cfg = OmegaConf.create(
        {
            "offline_data": _config(tmp_path, **changes),
            "env": {"train": {"max_episode_steps": 0}},
        }
    )
    with pytest.raises(ValueError, match=match):
        validate_unitree_offline_cfg(cfg)
