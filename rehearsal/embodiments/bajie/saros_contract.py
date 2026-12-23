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

"""The ``bajie`` embodiment of a Saros sidecar, checked against this package.

The native state is 28 values in the sidecar's order (:data:`STATE_FIELDS`),
with the end-effector orientation as an ``[x, y, z, w]`` quaternion in
``arm_base_link``. The actions are the right arm's chunk-anchored command and
the body commands the sidecar names
(:func:`~rehearsal.embodiments.bajie.actions.action_columns`).
"""

from __future__ import annotations

from typing import Any

from rehearsal.embodiments.bajie.actions import (
    GRIPPER_UNIT,
    NATIVE_STATE_DIM,
    action_columns,
)
from rehearsal.world_models.saros.contract import (
    CHUNK_ANCHOR_CONTRACT,
    _require_equal,
    _validate_normalization,
)
from rehearsal.world_models.saros.embodiments import SarosEmbodiment

#: Head and right-wrist cameras, in observation order.
CAMERAS = ("head", "right_wrist")
#: ``extras`` key of the native 28-value state.
NATIVE_STATE = "bajie_native_state"
FPS = 20

#: The sidecar's native state fields: name, size, unit, rotation encoding.
STATE_FIELDS = (
    ("right_eef_position", 3, "meter", None),
    ("right_eef_orientation", 4, "quaternion", "quaternion_xyzw"),
    ("right_gripper", 1, GRIPPER_UNIT, None),
    ("right_joint_position", 6, "radian", None),
    ("right_joint_velocity", 6, "radian_per_second", None),
    ("body_velocity", 3, "meter_per_second", None),
    ("body_angular_velocity", 1, "radian_per_second", None),
    ("body_height", 1, "meter", None),
    ("body_height_velocity", 1, "meter_per_second", None),
    ("head_camera_pitch", 1, "radian", None),
    ("head_camera_pitch_velocity", 1, "radian_per_second", None),
)


def validate_embodiment(model: Any, embodiment: Any) -> dict:
    """Check the sidecar's ``bajie`` entry and the URDF; return its visual spec."""
    from rehearsal.embodiments.bajie.kinematics import BAJIEKinematics

    _require_equal(embodiment.name, "bajie", "bajie embodiment")
    _require_equal(embodiment.payload.get("fps"), float(FPS), "bajie fps")
    _require_equal(embodiment.payload.get("timing"), "fixed_fps", "bajie timing")
    state, action = embodiment.state, embodiment.action
    _require_equal(state["dim"], NATIVE_STATE_DIM, "bajie state.dim")
    for label, spec in (("state", state), ("action", action)):
        _validate_normalization(spec, f"bajie {label}")
    expected, start = [], 0
    for name, size, unit, rotation in STATE_FIELDS:
        expected.append((name, start, size, unit, rotation))
        start += size
    keys = ("name", "start", "size", "unit", "rotation")
    _require_equal(
        [tuple(field.get(key) for key in keys) for field in state["fields"]],
        expected,
        "bajie native state fields",
    )
    action_columns(action)
    contract = action["source"]["source_action_contract"]
    for key, value in {
        "kind": CHUNK_ANCHOR_CONTRACT,
        "reference": "last_condition_frame",
        "prepared_target_row_offset": 0,
        "history_and_future_share_reference": True,
    }.items():
        _require_equal(contract[key], value, f"bajie action contract.{key}")
    anchor = embodiment.chunk_anchor
    if anchor is None:
        raise ValueError("Saros bajie needs its chunk_anchor entry.")
    for key, value in {
        "anchor_index": "C-1",
        "arm_names": ["right"],
        "pose_layout": "arm_major_xyz_quaternion_xyzw",
        "normalization_stage": "after_clip_reference_transform",
    }.items():
        _require_equal(anchor[key], value, f"bajie chunk_anchor.{key}")
    _require_equal(
        [view["camera_key"] for view in embodiment.visual["cameras"]],
        [f"observation.images.{camera}" for camera in CAMERAS],
        "bajie cameras",
    )
    BAJIEKinematics(model["bajie_urdf_path"])
    return embodiment.visual


def _adapter_class() -> type:
    from rehearsal.embodiments.bajie.saros_adapter import BAJIESarosAdapter

    return BAJIESarosAdapter


SAROS = SarosEmbodiment(
    embodiment="bajie",
    domains=("bajie",),
    action_space="eef_body12",
    validate_embodiment=validate_embodiment,
    adapter_class=_adapter_class,
)
