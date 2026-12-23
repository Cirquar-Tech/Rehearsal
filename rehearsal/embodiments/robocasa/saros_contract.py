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

"""Read-only validation of RoboCasa's Saros embodiment.

The ``robocasa_panda_omron`` domain conditions Wan on delta end-effector poses
relative to the chunk's last condition frame, accumulated from the OSC inputs
the simulator executes. Saros uses the same cumulative OSC encoding for
training and imagined rollouts.
"""

from typing import Any

from rehearsal.world_models.saros.contract import (
    SidecarEmbodiment,
    _require_equal,
    _validate_normalization,
)
from rehearsal.world_models.saros.embodiments import SarosEmbodiment

ADAPTER = "robocasa_native_v1"
ACTION_PROTOCOL = "robocasa_osc_cumulative_v1"
CAMERAS = ("left", "right", "wrist")
ACTION_FIELDS = (
    ("eef_cumulative_position_local", 0, 3, "meter", None),
    ("eef_cumulative_rotation_rot6d", 3, 6, "rotation_6d", None),
    ("gripper", 9, 1, "minus1_open_plus1_close", None),
    ("base_x_y_yaw_torso", 10, 4, "robocasa_native_input", None),
    ("control_mode", 14, 1, "minus1_arm_plus1_base", None),
)
STATE_FIELDS = (
    ("eef_position_base", 0, 3, "meter", None),
    ("eef_orientation_base", 3, 4, "quaternion", "quaternion_xyzw"),
    ("base_position_world", 7, 3, "meter", None),
    ("base_orientation_world", 10, 4, "quaternion", "quaternion_xyzw"),
    ("gripper_qpos", 14, 2, "meter", None),
)
DOMAIN = "robocasa_panda_omron"


def validate_robocasa_embodiment(model: Any, embodiment: SidecarEmbodiment) -> dict:
    """Require the trained camera, state, unit and OSC cumulative contracts."""
    del model
    action, state = embodiment.action, embodiment.state
    for label, spec, native, fields in (
        ("action", action, 15, ACTION_FIELDS),
        ("state", state, 16, STATE_FIELDS),
    ):
        name = f"robocasa {label}"
        _require_equal(spec.get("dim"), native, f"{name} dim")
        keys = ("name", "start", "size", "unit", "rotation")
        actual = tuple(tuple(f.get(k) for k in keys) for f in spec.get("fields", []))
        _require_equal(actual, fields, f"{name} fields")
        _validate_normalization(spec, name)
    source = action.get("source", {})
    # Accumulated per chunk from executed OSC inputs and the condition states.
    _require_equal(
        source.get("action_semantics"),
        "osc_cumulative_delta_eef",
        "robocasa action_semantics",
    )
    _require_equal(
        source.get("adapter"),
        {
            "feature_key": "action.osc",
            "kind": "osc_cumulative_anchor_v1",
            "state_key": "observation.state",
        },
        "robocasa action adapter",
    )
    if embodiment.chunk_anchor is not None:
        raise ValueError(
            "RoboCasa actions are encoded by the adapter, not a chunk anchor."
        )
    visual = embodiment.visual
    _require_equal(
        [v.get("camera_key") for v in visual.get("cameras", [])],
        [f"observation.images.{c}" for c in CAMERAS],
        "robocasa cameras",
    )
    return visual


def _adapter_class() -> type:
    from rehearsal.embodiments.robocasa.saros_adapter import RoboCasaWanAdapter

    return RoboCasaWanAdapter


SAROS = SarosEmbodiment(
    embodiment="robocasa",
    domains=(DOMAIN,),
    action_space="executed_osc12",
    validate_embodiment=validate_robocasa_embodiment,
    adapter_class=_adapter_class,
)
