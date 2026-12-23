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

"""Small LeRobot sources and explicitly synthetic Aloha geometry for CPU tests."""

import io
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from _fakes.saros import embodiment_entry, make_saros_config, write_saros_sidecar
from PIL import Image

from rehearsal.core.observation import CAMERA_KEY_PREFIX
from rehearsal.embodiments.aloha_realworld.contexts import CAMERAS


def make_realworld_config(tmp_path, monkeypatch):
    cfg, payload = make_saros_config(tmp_path, image_size=(240, 320))
    urdf = tmp_path / "ARX-X5.urdf"
    urdf.write_text(
        '<robot name="test">'
        + "".join(
            f'<joint name="joint{i}" type="revolute"><parent link="{"base_link" if i == 1 else f"link{i - 1}"}"/><child link="link{i}"/><origin xyz="0.1 0 0" rpy="0 0 0"/><axis xyz="0 0 1"/></joint>'
            for i in range(1, 7)
        )
        + "</robot>"
    )
    cfg.update(
        embodiment="aloha_realworld_v1",
        domain="aloha_arx_x5",
        realworld_urdf_path=str(urdf),
        realworld_policy_state_source="predicted_native_joint14_v1",
    )
    embodiment = embodiment_entry(payload)
    embodiment.update(
        id=16, name="aloha_arx_x5_commanded_eef_16", dataset="aloha_arx_x5", fps=30.0
    )
    action, state = embodiment["action"], embodiment["state"]
    state.update(dim=14, convention="Native slave-arm joints and grippers.")
    state["normalization"] = {"kind": "meanstd", "mean": [0.0] * 14, "std": [1.0] * 14}
    state["fields"] = []
    for arm, start in (("left", 0), ("right", 7)):
        state["fields"].extend(
            [
                {
                    "name": f"{arm}_joints",
                    "start": start,
                    "size": 6,
                    "unit": "radian",
                    "rotation": None,
                    "description": "Native arm joint positions.",
                },
                {
                    "name": f"{arm}_gripper",
                    "start": start + 6,
                    "size": 1,
                    "unit": "native_gripper_position",
                    "rotation": None,
                    "description": "Native gripper position.",
                },
            ]
        )
    state["source"] = {
        "eef_kinematics": [
            {
                "name": arm,
                "base_link": "base_link",
                "tip_link": "link6",
                "urdf": "/your/path/training.urdf",
                "joint_names": [f"joint{i}" for i in range(1, 7)],
                "joint_indices": list(range(start, start + 6)),
            }
            for arm, start in (("left", 0), ("right", 7))
        ],
    }
    for field in action["fields"]:
        if "gripper" in field["name"]:
            field["unit"] = "native_gripper_position"
    action["source"]["source_action_contract"]["target_endpoint_contract"] = {
        "kind": "observed_inverse_command_local_rot6d_v1"
    }
    visual = embodiment["visual"]
    visual.update(source_resolution=[480, 640], per_view_resize=[240, 320])
    for view, camera in zip(visual["cameras"], CAMERAS, strict=True):
        view["camera_key"] = CAMERA_KEY_PREFIX + camera
    cfg["view_metadata"] = visual["cameras"]
    write_saros_sidecar(cfg, payload)
    return cfg, payload


def realworld_policy_assets(root):
    """Minimal synthetic policy checkpoint for configuration checks."""
    root = Path(root)
    stats = root / "assets/test_realworld"
    stats.mkdir(parents=True, exist_ok=True)
    (stats / "norm_stats.json").write_text(
        json.dumps(
            {
                "norm_stats": {
                    name: {
                        "mean": [0.0] * 14,
                        "std": [1.0] * 14,
                        "q01": [-1.0] * 14,
                        "q99": [1.0] * 14,
                    }
                    for name in ("state", "actions")
                }
            }
        )
    )
    (root / "model.safetensors").write_bytes(b"header-only fixture")
    return str(root)


def write_lerobot_source(
    root, name, *, success, length=42, instruction="pass bottle", split=18
):
    directory = root / name
    (directory / "meta/episodes/chunk-000").mkdir(parents=True)
    (directory / "data/chunk-000").mkdir(parents=True)
    features = {
        key: {"dtype": "float32", "shape": [14]}
        for key in ("observation.state", "action")
    }
    features.update(
        {
            CAMERA_KEY_PREFIX + camera: {"dtype": "image", "shape": [480, 640, 3]}
            for camera in CAMERAS
        }
    )
    (directory / "meta/info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v3.0",
                "fps": 30,
                "total_episodes": 1,
                "total_frames": length,
                "features": features,
            }
        )
    )
    pq.write_table(
        pa.Table.from_pylist([{"task_index": 0, "task": instruction}]),
        directory / "meta/tasks.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "episode_index": 0,
                    "length": length,
                    "dataset_from_index": 0,
                    "dataset_to_index": length,
                }
            ]
        ),
        directory / "meta/episodes/chunk-000/file-000.parquet",
    )
    rows = []
    for frame in range(length):
        row = {
            "index": frame,
            "episode_index": 0,
            "frame_index": frame,
            "task_index": 0,
            "task_success": success,
            "source_episode_id": "source-zero",
            "observation.state": [frame / 100.0] * 14,
            "action": [1.0 + frame / 100.0] * 14,
        }
        for view, camera in enumerate(CAMERAS):
            image = np.zeros((480, 640, 3), np.uint8)
            image[:] = (frame, 10 + view, 200)
            output = io.BytesIO()
            Image.fromarray(image).save(output, format="PNG")
            row[CAMERA_KEY_PREFIX + camera] = {"bytes": output.getvalue(), "path": None}
        rows.append(row)
    for index, subset in enumerate((rows[:split], rows[split:])):
        pq.write_table(
            pa.Table.from_pylist(subset),
            directory / f"data/chunk-000/file-{index:03d}.parquet",
            row_group_size=7,
        )


def realworld_data_config(root):
    return {
        "root": str(root),
        "tasks": ["handover", "other"],
        "task_sources": {
            "handover": [
                {"directory": "demo", "expected_episodes": 1},
                {"directory": "rollout", "expected_episodes": 1},
            ],
            "other": [{"directory": "other", "expected_episodes": 1}],
        },
        "sampling": "uniform_anchors",
        "anchor_stride": 20,
        "cache_size": 2,
        "native_view_size": [480, 640],
        "history_frames": 0,
        "history_image_size": [240, 320],
    }


RUBRIC_ID = "T05-S01"


def write_rubric_files(
    directory, *, protocol="fixture_realworld_rubric", episodes=None
):
    """Write example rubrics and the windows that reference them."""
    from _fakes.robodojo import robodojo_rubric

    rubrics = Path(directory) / "rubrics.json"
    rubrics.write_text(
        json.dumps(
            {
                "format": "realworld_rubric_set",
                "protocol": {"name": protocol},
                "rubrics": {
                    RUBRIC_ID: robodojo_rubric(
                        rubric_id=RUBRIC_ID, task="handover_bottle"
                    )
                },
            }
        )
    )
    subtask = {
        "key": RUBRIC_ID,
        "goal": "Pick up the bottle with the left gripper.",
        "hands": ["left"],
        "object": "bottle",
    }
    windows = Path(directory) / "windows.json"
    windows.write_text(
        json.dumps(
            {
                "format": "realworld_windows",
                "window_length": 40,
                "episodes": episodes
                or {
                    "demo/0": {
                        "task": "handover",
                        "windows": [{"frame": 1, "subtask": subtask}],
                    }
                },
            }
        )
    )
    return rubrics, windows
