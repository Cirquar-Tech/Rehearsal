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

"""Synthetic geometry and sidecar metadata for RoboDojo CPU tests."""

import json

import numpy as np
from _fakes.saros import embodiment_entry, make_saros_config, write_saros_sidecar
from scipy.spatial.transform import Rotation


def synthetic_geometry(tmp_path):
    path = tmp_path / "ARX-X5.urdf"
    axes = ("0 0 1", "0 1 0", "0 1 0", "1 0 0", "0 1 0", "1 0 0")
    path.write_text(
        '<robot name="test">'
        + "".join(
            f'<joint name="joint{i}" type="revolute"><parent link="{"base_link" if i == 1 else f"link{i - 1}"}"/>'
            f'<child link="link{i}"/><origin xyz="0.08 0 0.04"/><axis xyz="{axis}"/>'
            '<limit lower="-3.14" upper="3.14"/></joint>'
            for i, axis in enumerate(axes, 1)
        )
        + "</robot>"
    )
    left = np.eye(4)
    left[:3, :3] = Rotation.from_euler("z", 0.7).as_matrix()
    left[:3, 3] = [-0.3, -0.45, 0.765]
    right = left.copy()
    right[0, 3] = 0.3
    return {
        "urdf_path": str(path),
        "base_transforms": {"left": left.tolist(), "right": right.tolist()},
    }


def write_cosmos_checkpoint(directory, payload, **changes):
    """A converted RoboDojo Cosmos checkpoint's contract and registry (no weights)."""
    directory.mkdir()
    contract = {
        "embodiment": "robodojo_arx_x5",
        "views": [
            f"observation.images.{camera}"
            for camera in ("cam_high", "cam_left_wrist", "cam_right_wrist")
        ],
        "height": 240,
        "width": 320,
        "chunk_length": 20,
        "action_dim": 20,
        "state_dim": 16,
        **changes,
    }
    (directory / "cosmos_wm_serving.json").write_text(json.dumps(contract))
    (directory / "cosmos_config.json").write_text(
        json.dumps({"embodiments": payload["embodiments"]})
    )
    return directory


def make_robodojo_config(tmp_path):
    cfg, payload = make_saros_config(tmp_path, image_size=(240, 320))
    geometry = synthetic_geometry(tmp_path)
    cfg.update(
        embodiment="robodojo_eef_v1",
        domain="robodojo_arx_x5",
        robodojo_urdf_path=geometry["urdf_path"],
        ik=dict(
            position_tolerance=0.02,
            rotation_tolerance=0.15,
            max_joint_step=1.0,
            max_nfev=100,
            max_restarts=8,
            on_failure="raise",
        ),
    )
    entry = embodiment_entry(payload)
    entry.update(name="robodojo_arx_x5", dataset="robodojo_arx_x5")
    for field in entry["state"]["fields"]:
        if field["name"].endswith("_position"):
            field["name"] += "_env"
        elif field["name"].endswith("_orientation"):
            field["name"] += "_world"
    for spec in (entry["state"], entry["action"]):
        for field in spec["fields"]:
            if "gripper" in field["name"]:
                field["unit"] = "normalized_gripper_opening_0_1"
    entry["state"]["source"] = {
        "base_transforms": geometry["base_transforms"],
        "kinematics": [
            {
                "base_link": "base_link",
                "tip_link": "link6",
            }
        ],
    }
    write_saros_sidecar(cfg, payload)
    return cfg, payload


RUBRIC_ID = "T25-S01"


def robodojo_rubric(rubric_id=RUBRIC_ID, task="stack_bowls"):
    """A template rubric in the annotation's layout: one HARD and one SOFT item."""
    goal = "Lift the top bowl."
    return {
        "rubric_id": rubric_id,
        "task": task,
        "subtask": {"id": rubric_id, "name": "PickBowl", "stage": "pick", "goal": goal},
        "items": [
            {
                "id": rubric_id,
                "kind": "HARD",
                "name": "Bowl lifted",
                "goal": goal,
                "definition": "Is the top bowl clear of the stack?",
                "score_anchors": {"0": "Touching the stack.", "1": "Lifted clear."},
                "rules": ["Look for a gap under the bowl."],
            },
            {
                "id": "S01",
                "kind": "SOFT",
                "name": "Grasped at the Middle",
                "definition": "Whether the fingers close near the middle.",
                "activation_condition": "The fingers close on the target.",
                "observation_focus": "The fingers on the target.",
                "phase_condition": "Judge at the closing.",
                "role_rule": "Only where it is grasped.",
                "score_anchors": {"0": "At an end.", "1": "Near the middle."},
            },
        ],
        "soft_rules": ["Check the grip on the rim."],
        "precision_rule": "Ignore the bowl color.",
        "hard_criteria": [{"criterion_id": rubric_id}],
        "soft_criteria": [{"criterion_id": "S01"}],
        "criterion_order": [rubric_id, "S01"],
    }


def write_rubric_files(directory, *, protocol="fixture_robodojo_rubric", episodes=None):
    """Write example rubrics and the windows that reference them."""
    rubrics = directory / "rubrics.json"
    rubrics.write_text(
        json.dumps(
            {
                "format": "robodojo_rubric_set",
                "protocol": {"name": protocol},
                "rubrics": {RUBRIC_ID: robodojo_rubric()},
            }
        )
    )
    subtask = {
        "key": RUBRIC_ID,
        "goal": "Pick up bowl_2 from the stack.",
        "hands": ["left"],
        "object": "bowl_2",
    }
    windows = directory / "windows.json"
    windows.write_text(
        json.dumps(
            {
                "format": "robodojo_windows",
                "window_length": 40,
                "episodes": episodes
                or {
                    "rollout/0": {
                        "task": "stack_bowls",
                        "windows": [{"frame": 20, "subtask": subtask}],
                    }
                },
            }
        )
    )
    return rubrics, windows
