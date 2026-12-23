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

"""Exact Aloha ``aloha_arx_x5`` domain contract and read-only URDF identity."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from rehearsal.embodiments.aloha_realworld.actions import GRIPPER_UNIT
from rehearsal.world_models.saros.contract import (
    CHUNK_ANCHOR_CONTRACT,
    SidecarEmbodiment,
    _mapping,
    _require_equal,
    _validate_normalization,
)
from rehearsal.world_models.saros.embodiments import SarosEmbodiment

ADAPTER = "aloha_realworld_v1"
DOMAIN = "aloha_arx_x5"


def realworld_geometry_identity(model: Any, state: Mapping[str, Any]) -> dict[str, Any]:
    """Check the two arm chains and locate the configured URDF."""
    entries = state.get("source", {}).get("eef_kinematics")
    if not isinstance(entries, list) or len(entries) != 2:
        raise ValueError(f"{DOMAIN} requires both slave-arm kinematics.")
    for arm, start, entry in zip(("left", "right"), (0, 7), entries, strict=True):
        for key, value in {
            "name": arm,
            "base_link": "base_link",
            "tip_link": "link6",
            "joint_indices": list(range(start, start + 6)),
            "joint_names": [f"joint{i}" for i in range(1, 7)],
        }.items():
            _require_equal(entry.get(key), value, f"aloha eef_kinematics.{key}")
    value = model["realworld_urdf_path"]
    if not value:
        raise FileNotFoundError("Set paths.realworld.urdf to the Aloha URDF.")
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Aloha URDF not found: {path}")
    return {
        "urdf_path": str(path),
        "base_link": "base_link",
        "tip_link": "link6",
        "arms": entries,
    }


def validate_realworld_embodiment(
    model: Any, embodiment: SidecarEmbodiment
) -> dict[str, Any]:
    _require_equal(
        model["realworld_policy_state_source"],
        "predicted_native_joint14_v1",
        "realworld_policy_state_source",
    )
    action, state = embodiment.action, embodiment.state
    _require_equal(embodiment.payload.get("fps"), 30.0, "aloha fps")
    for label, spec, width in (("action", action, 20), ("state", state, 14)):
        _require_equal(spec.get("dim"), width, f"aloha {label}.dim")
        _validate_normalization(spec, f"aloha {label}")
    action_fields = []
    state_fields = []
    for arm, offset, native_offset in (("left", 0, 0), ("right", 10, 7)):
        action_fields.extend(
            [
                (f"{arm}_command_delta_position_local", offset, 3, "meter", None),
                (
                    f"{arm}_command_delta_rotation_rot6d",
                    offset + 3,
                    6,
                    "rotation_6d",
                    None,
                ),
                (f"{arm}_gripper_command", offset + 9, 1, GRIPPER_UNIT, None),
            ]
        )
        state_fields.extend(
            [
                (f"{arm}_joints", native_offset, 6, "radian", None),
                (f"{arm}_gripper", native_offset + 6, 1, GRIPPER_UNIT, None),
            ]
        )
    keys = ("name", "start", "size", "unit", "rotation")
    for spec, expected in ((action, action_fields), (state, state_fields)):
        fields = spec.get("fields", [])
        if [tuple(f.get(key) for key in keys) for f in fields] != expected:
            raise ValueError(
                f"Aloha action/state fields differ from the native {DOMAIN} contract."
            )
    source = _mapping(action.get("source"), "aloha action source")
    for key, value in {
        "action_semantics": "commanded_delta_eef",
        "action_label_origin": "independently_recorded_commands",
        "adapter": {
            "kind": "direct_feature_v1",
            "feature_key": "action.step_delta_eef_legacy",
        },
    }.items():
        _require_equal(source.get(key), value, f"aloha action.{key}")
    contract = _mapping(
        source.get("source_action_contract"), "aloha source_action_contract"
    )
    expected_contract = {
        "kind": CHUNK_ANCHOR_CONTRACT,
        "reference": "last_condition_frame",
        "history_and_future_share_reference": True,
        "non_eef_channels": "preserve_legacy_row_values",
        "prepared_target_row_offset": 0,
        "target_endpoint_contract": {"kind": "observed_inverse_command_local_rot6d_v1"},
    }
    if set(contract) != set(expected_contract):
        raise ValueError("Aloha source_action_contract fields disagree.")
    # Per key: _require_equal is type-strict only at the top level (False == 0).
    for key, value in expected_contract.items():
        _require_equal(contract.get(key), value, f"aloha source_action_contract.{key}")
    geometry = embodiment.chunk_anchor
    if geometry is None:
        raise ValueError(f"{DOMAIN} requires a chunk_anchor embodiment.")
    for key, value in {
        "anchor": "last_condition_frame",
        "anchor_index": "C-1",
        "arm_names": ["left", "right"],
        "historical_actions": "reexpress_in_same_last_condition_reference",
        "normalization_stage": "after_clip_reference_transform",
        "pose_layout": "arm_major_xyz_quaternion_xyzw",
        "observed_column": "observation.eef_pose_xyzw",
        "target_column": "action.eef_target_pose_xyzw",
    }.items():
        _require_equal(geometry.get(key), value, f"aloha chunk_anchor_geometry.{key}")
    visual = embodiment.visual
    expected_cameras = [
        f"observation.images.{camera}"
        for camera in ("head", "left_wrist", "right_wrist")
    ]
    if [v.get("camera_key") for v in visual.get("cameras", [])] != expected_cameras:
        raise ValueError("Aloha cameras must be ordered head, left_wrist, right_wrist.")
    realworld_geometry_identity(model, state)
    return visual


def _adapter_class() -> type:
    from rehearsal.embodiments.aloha_realworld.saros_adapter import RealWorldWanAdapter

    return RealWorldWanAdapter


#: Native joint14 states and commanded EEF20 actions in the ``aloha_arx_x5`` domain.
SAROS = SarosEmbodiment(
    embodiment="realworld",
    domains=(DOMAIN,),
    action_space="eef_world16",
    validate_embodiment=validate_realworld_embodiment,
    adapter_class=_adapter_class,
)
