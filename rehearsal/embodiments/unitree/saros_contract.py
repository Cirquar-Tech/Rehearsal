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

"""Saros and Cosmos3 registry for Unitree G1-D with Dex1 grippers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rehearsal.embodiments.unitree.embodiment import CAMERAS, ROBOT_MODEL
from rehearsal.world_models.saros.contract import (
    SidecarEmbodiment,
    _mapping,
    _require_equal,
    _validate_normalization,
)
from rehearsal.world_models.saros.embodiments import SarosEmbodiment

DOMAIN = "unitree_g1d_dex1"
ARMS = ("left", "right")
BASE = "torso_link"
TIP = "dex1_base_link"
STATE_DIM = 20
ACTION_DIM = 25

# Registry order, widths and physical units before normalization.
STATE_FIELDS = (
    ("left_arm_joint_position", 7, "radian"),
    ("right_arm_joint_position", 7, "radian"),
    ("gripper_opening_left_right", 2, "normalized_open_fraction"),
    ("lift_height", 1, "meter"),
    ("waist_yaw_pitch", 2, "radian"),
    ("waist_pitch_velocity", 1, "radian_per_second"),
)
ACTION_FIELDS = (
    ("left_command_delta_position_local", 3, "meter"),
    ("left_command_delta_rotation_rot6d", 6, "rotation_6d"),
    ("left_gripper_command", 1, "normalized_open_fraction"),
    ("right_command_delta_position_local", 3, "meter"),
    ("right_command_delta_rotation_rot6d", 6, "rotation_6d"),
    ("right_gripper_command", 1, "normalized_open_fraction"),
    ("agv_cmd", 3, "recorded_body_command"),
    ("waist_pitch_target", 1, "radian"),
    ("waist_pitch_target_velocity", 1, "radian_per_second"),
)


def validate_embodiment(model: Any, embodiment: SidecarEmbodiment) -> dict:
    """Bind the trained observation and command layouts to their FK asset."""
    _require_equal(embodiment.name, DOMAIN, f"{ROBOT_MODEL} embodiment")
    _require_equal(embodiment.payload.get("fps"), 20.0, f"{ROBOT_MODEL} fps")
    _require_equal(
        embodiment.payload.get("timing"), "physical_time", f"{ROBOT_MODEL} timing"
    )
    for label, spec, fields, width in (
        ("state", embodiment.state, STATE_FIELDS, STATE_DIM),
        ("action", embodiment.action, ACTION_FIELDS, ACTION_DIM),
    ):
        _require_equal(spec.get("dim"), width, f"{ROBOT_MODEL} {label}.dim")
        expected, start = [], 0
        for name, size, unit in fields:
            expected.append((name, start, size, unit, None))
            start += size
        keys = ("name", "start", "size", "unit", "rotation")
        _require_equal(
            [tuple(field.get(key) for key in keys) for field in spec["fields"]],
            expected,
            f"{ROBOT_MODEL} {label} fields",
        )
        _validate_normalization(spec, f"{ROBOT_MODEL} {label}")

    anchor = _mapping(embodiment.chunk_anchor, f"{ROBOT_MODEL} chunk_anchor")
    for key, value in {
        "anchor": "last_condition_frame",
        "arm_names": list(ARMS),
        "historical_actions": "reexpress_in_same_last_condition_reference",
        "normalization_stage": "after_clip_reference_transform",
        "pose_layout": "arm_major_xyz_quaternion_xyzw",
    }.items():
        _require_equal(anchor.get(key), value, f"{ROBOT_MODEL} chunk_anchor.{key}")
    source = _mapping(embodiment.action.get("source"), f"{ROBOT_MODEL} action source")
    _require_equal(
        source.get("same_row_command"), True, f"{ROBOT_MODEL} same_row_command"
    )
    fk = _mapping(source.get("fk"), f"{ROBOT_MODEL} FK")
    _require_equal(fk.get("base"), BASE, f"{ROBOT_MODEL} FK base")
    _require_equal(fk.get("tip"), f"left/right_{TIP}", f"{ROBOT_MODEL} FK tip")
    path = Path(model["unitree_urdf_path"]).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"{ROBOT_MODEL} URDF not found: {path}")
    visual = embodiment.visual
    _require_equal(
        [view["camera_key"] for view in visual["cameras"]],
        [f"observation.images.{camera}" for camera in CAMERAS],
        f"{ROBOT_MODEL} cameras",
    )
    return visual


def _adapter_class() -> type:
    from rehearsal.embodiments.unitree.saros_adapter import UnitreeSarosAdapter

    return UnitreeSarosAdapter


SAROS = SarosEmbodiment(
    embodiment="unitree",
    domains=(DOMAIN,),
    action_space="unitree19",
    validate_embodiment=validate_embodiment,
    adapter_class=_adapter_class,
)
