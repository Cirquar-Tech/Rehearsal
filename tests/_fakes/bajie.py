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

"""Synthetic BAJIE geometry, sidecar, recordings and policy assets for CPU tests.

The URDF is a small made-up chain with BAJIE's link and joint names (made-up
offsets, axes and limits); no real robot description, recording or statistic
is used.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from _fakes.robodojo import robodojo_rubric
from _fakes.saros import embodiment_entry, make_saros_config, write_saros_sidecar

from rehearsal.embodiments.bajie.saros_contract import CAMERAS, STATE_FIELDS

AXES = ("0 0 1", "0 1 0", "0 1 0", "1 0 0", "0 1 0", "0 0 1")
#: A joint configuration away from singularities.
JOINTS = np.array([0.1, 0.4, -0.6, 0.2, 0.5, -0.3])
VIEWS = [
    {
        "camera_key": "observation.images.head",
        "description": "BAJIE head-mounted workspace RGB camera.",
        "dropout_protected": True,
    },
    {
        "camera_key": "observation.images.right_wrist",
        "description": "BAJIE right wrist-mounted RGB camera.",
        "dropout_protected": False,
    },
]


def synthetic_urdf(directory: Path) -> Path:
    """A made-up arm with BAJIE's chain: arm_base_link, joint1..joint6, the fixed
    gripper_link and objects_link, and a lift link the chain does not cross."""
    joints = [
        '<joint name="arm_base_joint" type="fixed"><parent link="lift_link"/>'
        '<child link="arm_base_link"/><origin xyz="0.02 -0.12 0.25" rpy="0 1.2 0"/></joint>'
    ]
    parent = "arm_base_link"
    for index, axis in enumerate(AXES, 1):
        child = f"arm{index}_link"
        joints.append(
            f'<joint name="joint{index}" type="revolute"><parent link="{parent}"/>'
            f'<child link="{child}"/><origin xyz="0.05 0.02 0.1" rpy="0.1 0 0"/>'
            f'<axis xyz="{axis}"/><limit lower="-3.1" upper="3.1"/></joint>'
        )
        parent = child
    joints += [
        '<joint name="gripper_joint" type="fixed"><parent link="arm6_link"/>'
        '<child link="gripper_link"/><origin xyz="0 0 0.06" rpy="0 0 0"/></joint>',
        '<joint name="object_joint" type="fixed"><parent link="gripper_link"/>'
        '<child link="objects_link"/><origin xyz="0 0 0.1" rpy="0 -1.2 0"/></joint>',
        '<joint name="finger_joint" type="revolute"><parent link="gripper_link"/>'
        '<child link="finger_link"/><axis xyz="0 0 1"/>'
        '<limit lower="0" upper="0.5"/></joint>',
    ]
    path = directory / "BAJIE.urdf"
    path.write_text(f'<robot name="synthetic_bajie">{"".join(joints)}</robot>')
    return path


def _fields(entries):
    fields, start = [], 0
    for name, size, unit, rotation in entries:
        fields.append(
            {
                "name": name,
                "start": start,
                "size": size,
                "unit": unit,
                "rotation": rotation,
                "description": "",
            }
        )
        start += size
    return fields


#: The action fields of the sidecar's bajie entry.
ACTION_FIELDS = (
    ("right_command_delta_position_local", 3, "meter", None),
    ("right_command_delta_rotation_rot6d", 6, "rotation_6d", None),
    ("right_gripper_command", 1, "native_gripper_ratio", None),
    ("body_velocity", 3, "meter_per_second", None),
    ("body_yaw_velocity", 1, "radian_per_second", None),
)
#: The two body commands a later sidecar may add.
LIFT_AND_PITCH = (
    ("body_height_velocity", 1, "meter_per_second", None),
    ("head_camera_pitch_velocity", 1, "radian_per_second", None),
)


def make_bajie_config(tmp_path, *, action_fields=ACTION_FIELDS):
    """A Saros config and sidecar whose only embodiment is a ``bajie`` entry."""
    cfg, payload = make_saros_config(tmp_path, image_size=(240, 320))
    urdf = synthetic_urdf(tmp_path)
    cfg.update(
        embodiment="bajie_eef",
        domain="bajie",
        bajie_urdf_path=str(urdf),
        view_metadata=copy.deepcopy(VIEWS),
    )
    entry = embodiment_entry(payload)
    action_dim = sum(size for _, size, _, _ in action_fields)
    entry.update(name="bajie", dataset="bajie", fps=20.0)
    entry["state"] = {
        "dim": 28,
        "fields": _fields(STATE_FIELDS),
        "normalization": {"kind": "meanstd", "mean": [0.0] * 30, "std": [1.0] * 30},
        "source": {"eef_kinematics": [], "kinematics": []},
    }
    action = entry["action"]
    action.update(
        dim=action_dim,
        fields=_fields(action_fields),
        normalization={
            "kind": "meanstd",
            "mean": [0.0] * action_dim,
            "std": [1.0] * action_dim,
        },
    )
    action["source"]["source_action_contract"]["target_endpoint_contract"] = {
        "kind": "observed_inverse_command_local_rot6d_v1"
    }
    entry["chunk_anchor"]["arm_names"] = ["right"]
    entry["visual"]["cameras"] = copy.deepcopy(VIEWS)
    write_saros_sidecar(cfg, payload)
    return cfg, payload


def native_state(kinematics, joints, *, gripper=0.6, body=(0.2, 0.0, 0.0, 0.3)):
    """A native 28-value state whose end-effector pose is FK of ``joints``."""
    pose = kinematics.poses(np.asarray(joints))
    state = np.zeros(28, dtype=np.float32)
    state[:3] = pose[:3]
    state[3:7] = pose[[4, 5, 6, 3]]  # wxyz -> xyzw
    state[7] = gripper
    state[8:14] = joints
    state[14:20] = 0.01
    state[20:24] = body
    state[24] = 0.27
    state[26] = 0.45
    return state


def write_recordings(root, task, *, episodes=2, length=61, instruction=None):
    """One task directory of LeRobot v3 recordings (videos are decoder stubs).

    Frame ``f`` of episode ``e`` has native state ``e + f / 100`` everywhere
    (finite, recognizable) and action ``e + f / 100 + 1``.
    """
    base = Path(root) / task
    (base / "meta/episodes/chunk-000").mkdir(parents=True)
    (base / "data/chunk-000").mkdir(parents=True)
    features = {
        "observation.state.native": {"dtype": "float32", "shape": [28]},
        "action": {"dtype": "float32", "shape": [11]},
        **{
            f"observation.images.{camera}": {"dtype": "video", "shape": [400, 640, 3]}
            for camera in CAMERAS
        },
    }
    info = {
        "codebase_version": "v3.0",
        "fps": 20,
        "features": features,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
    }
    (base / "meta/info.json").write_text(json.dumps(info))
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"task_index": 0, "task": "an old instruction"},
                {"task_index": 1, "task": instruction or f"do {task}"},
            ]
        ),
        base / "meta/tasks.parquet",
    )
    rows, metadata = [], []
    for eid in range(episodes):
        episode = {
            "episode_index": eid,
            "length": length,
            "tasks": [instruction or f"do {task}"],
            "data/chunk_index": 0,
            "data/file_index": 0,
        }
        for camera in CAMERAS:
            key = f"videos/observation.images.{camera}"
            episode.update(
                {
                    f"{key}/chunk_index": 0,
                    f"{key}/file_index": eid,
                    f"{key}/from_timestamp": 0.5,
                }
            )
            path = (
                base
                / f"videos/observation.images.{camera}/chunk-000/file-{eid:03d}.mp4"
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"synthetic-decoder-stub")
        metadata.append(episode)
        for frame in range(length):
            rows.append(
                {
                    "episode_index": eid,
                    "frame_index": frame,
                    "task_index": int(frame >= 10),
                    "observation.state.native": [eid + frame / 100] * 28,
                    "action": [eid + frame / 100 + 1] * 11,
                }
            )
    pq.write_table(
        pa.Table.from_pylist(metadata),
        base / "meta/episodes/chunk-000/file-000.parquet",
    )
    pq.write_table(pa.Table.from_pylist(rows), base / "data/chunk-000/file-000.parquet")
    return base


RUBRIC_ID = "T03-S01"


def write_rubric_files(directory, *, protocol="fixture_bajie_rubric", episodes=None):
    """Write example rubrics and the windows that reference them."""
    rubrics = Path(directory) / "rubrics.json"
    rubrics.write_text(
        json.dumps(
            {
                "format": "bajie_rubric_set",
                "protocol": {"name": protocol},
                "rubrics": {
                    RUBRIC_ID: robodojo_rubric(rubric_id=RUBRIC_ID, task="pass_cola")
                },
            }
        )
    )
    subtask = {
        "key": RUBRIC_ID,
        "goal": "Pick up the can of cola.",
        "hands": ["right"],
        "object": "cola",
    }
    windows = Path(directory) / "windows.json"
    windows.write_text(
        json.dumps(
            {
                "format": "bajie_windows",
                "window_length": 40,
                "episodes": episodes
                or {
                    "pass_cola/0": {
                        "task": "pass_cola",
                        "windows": [{"frame": 10, "subtask": subtask}],
                    }
                },
            }
        )
    )
    return rubrics, windows


def bajie_policy_assets(root):
    """The Aloha + BAJIE checkpoint files the BAJIE recipe gate reads, header-only."""
    from rehearsal.policies.openpi.contracts import checkpoint_contract

    root = Path(root)
    contract = checkpoint_contract("_fakes.policy_configs:bajie")
    stats_path = root / contract.norm_stats
    stats_path.parent.mkdir(parents=True)
    ones = [1.0] * 11
    stats = {
        "state": {"mean": [0.0] * 11, "std": ones, "q01": [-1.0] * 11, "q99": ones},
        # The last action is constant, as the head-pitch velocity is.
        "actions": {
            "mean": [0.0] * 11,
            "std": [0.5] * 10 + [0.0],
            "q01": [-1.0] * 10 + [0.0],
            "q99": [1.0] * 10 + [0.0],
        },
    }
    stats_path.write_text(json.dumps({"norm_stats": stats}))
    (stats_path.parent / "action_normalization.json").write_text(
        json.dumps(
            {
                "action_normalization": "valid_window_minmax_clip_v1",
                "action_min": stats["actions"]["q01"],
                "action_max": stats["actions"]["q99"],
            }
        )
    )
    (root / "model.safetensors").write_bytes(b"header-only fixture")
    return str(root)
