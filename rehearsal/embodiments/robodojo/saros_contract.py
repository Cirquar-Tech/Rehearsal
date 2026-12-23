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

"""RoboDojo ARX-X5 EEF sidecar and geometry identity, without simulator imports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from rehearsal.embodiments.robodojo.embodiment import CAMERAS, validate_base_transforms
from rehearsal.world_models.saros.contract import (
    CHUNK_ANCHOR_CONTRACT,
    _require_equal,
    _validate_normalization,
)
from rehearsal.world_models.saros.embodiments import SarosEmbodiment

DOMAIN = "robodojo_arx_x5"


def geometry_identity(model: Any, state: dict) -> dict:
    source = state["source"]
    entries = source["kinematics"]
    if len(entries) != 1:
        raise ValueError("RoboDojo requires one shared URDF for both ARX-X5 arms.")
    entry = entries[0]
    for key, value in (("base_link", "base_link"), ("tip_link", "link6")):
        _require_equal(entry[key], value, f"robodojo kinematics.{key}")
    path = Path(model["robodojo_urdf_path"]).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"RoboDojo URDF not found: {path}")
    bases = source["base_transforms"]
    validate_base_transforms(bases)
    return {"urdf_path": str(path), "base_transforms": bases}


def validate_embodiment(model: Any, embodiment: Any) -> dict:
    _require_equal(embodiment.name, DOMAIN, "robodojo embodiment")
    _require_equal(embodiment.payload.get("fps"), 25.0, "robodojo fps")
    _require_equal(embodiment.payload.get("timing"), "fixed_fps", "robodojo timing")
    for kind, width in (("state", 16), ("action", 20)):
        spec = getattr(embodiment, kind)
        _require_equal(spec["dim"], width, f"robodojo {kind}.dim")
        _validate_normalization(spec, f"robodojo {kind}")
    fields = []
    for arm, offset in (("left", 0), ("right", 8)):
        fields += [
            (f"{arm}_eef_position_env", offset, 3, "meter", None),
            (
                f"{arm}_eef_orientation_world",
                offset + 3,
                4,
                "quaternion",
                "quaternion_wxyz",
            ),
            (f"{arm}_gripper", offset + 7, 1, "normalized_gripper_opening_0_1", None),
        ]
    keys = ("name", "start", "size", "unit", "rotation")
    actual = [tuple(f.get(k) for k in keys) for f in embodiment.state["fields"]]
    _require_equal(actual, fields, "robodojo native state fields")
    action_fields = []
    for arm, offset in (("left", 0), ("right", 10)):
        action_fields += [
            (f"{arm}_command_delta_position_local", offset, 3, "meter", None),
            (f"{arm}_command_delta_rotation_rot6d", offset + 3, 6, "rotation_6d", None),
            (
                f"{arm}_gripper_command",
                offset + 9,
                1,
                "normalized_gripper_opening_0_1",
                None,
            ),
        ]
    _require_equal(
        [tuple(f.get(k) for k in keys) for f in embodiment.action["fields"]],
        action_fields,
        "robodojo action fields",
    )
    contract = embodiment.action["source"]["source_action_contract"]
    for key, value in {
        "kind": CHUNK_ANCHOR_CONTRACT,
        "reference": "last_condition_frame",
        "prepared_target_row_offset": 0,
        "history_and_future_share_reference": True,
    }.items():
        _require_equal(contract[key], value, f"robodojo action contract.{key}")
    anchor = embodiment.chunk_anchor
    if anchor is None:
        raise ValueError("RoboDojo requires a chunk_anchor entry.")
    for key, value in {
        "anchor_index": "C-1",
        "arm_names": ["left", "right"],
        "pose_layout": "arm_major_xyz_quaternion_xyzw",
        "observed_column": "observation.eef_pose_xyzw",
        "target_column": "action.eef_target_pose_xyzw",
        "normalization_stage": "after_clip_reference_transform",
    }.items():
        _require_equal(anchor[key], value, f"robodojo chunk_anchor.{key}")
    _require_equal(
        [v["camera_key"] for v in embodiment.visual["cameras"]],
        [f"observation.images.{c}" for c in CAMERAS],
        "robodojo cameras",
    )
    geometry_identity(model, embodiment.state)
    ik = model["ik"]
    expected_ik_keys = {
        "position_tolerance",
        "rotation_tolerance",
        "max_joint_step",
        "max_nfev",
        "max_restarts",
        "on_failure",
    }
    if ik is None or set(ik) != expected_ik_keys:
        raise ValueError(f"RoboDojo IK requires exactly {sorted(expected_ik_keys)}.")
    if any(
        type(ik[k]) not in (int, float) or not np.isfinite(ik[k]) or ik[k] <= 0
        for k in ("position_tolerance", "rotation_tolerance", "max_joint_step")
    ):
        raise ValueError("RoboDojo requires positive finite IK tolerances.")
    if type(ik["max_nfev"]) is not int or ik["max_nfev"] < 1:
        raise ValueError("RoboDojo IK max_nfev must be a positive integer.")
    if type(ik["max_restarts"]) is not int or ik["max_restarts"] < 0:
        raise ValueError("RoboDojo IK max_restarts must be a nonnegative integer.")
    if ik["on_failure"] not in ("raise", "truncate"):
        raise ValueError("RoboDojo IK on_failure must be 'raise' or 'truncate'.")
    return embodiment.visual


def _adapter_class() -> type:
    from rehearsal.embodiments.robodojo.saros_adapter import RoboDojoSarosAdapter

    return RoboDojoSarosAdapter


SAROS = SarosEmbodiment(
    embodiment="robodojo",
    domains=(DOMAIN,),
    action_space="joint14",
    validate_embodiment=validate_embodiment,
    adapter_class=_adapter_class,
)
