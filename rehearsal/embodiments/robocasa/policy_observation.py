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

"""RoboCasa policy states; every model resizes its own camera images."""

from typing import Any

import torch

from rehearsal.core.observation import EXTRAS
from rehearsal.embodiments.robocasa.poses import native_to_policy_state

#: How native grip-site states become the policy's hand-body states.
POLICY_STATES = "recorded_hand_body16_or_grip_to_hand_rotation_v1"
#: Width of the hand-body state consumed by the RoboCasa policy.
POLICY_STATE_DIM = 16


def robocasa_policy_states(observation: dict[str, Any]) -> torch.Tensor:
    """Return supplied hand-body policy states, else rotated native16."""
    native = torch.as_tensor(observation["states"]).detach().cpu().float()
    state = (observation.get(EXTRAS) or {}).get("policy_states")
    if state is None:
        state = native_to_policy_state(native)
    state = torch.as_tensor(state).detach().cpu().float()
    if (
        state.shape != native.shape
        or state.shape[-1] != POLICY_STATE_DIM
        or not state.isfinite().all()
    ):
        raise ValueError("RoboCasa policy states must match native16 batch shape.")
    return state.clone()


def robocasa_transition_state_schema(*, chunk_idx: int) -> dict[str, Any]:
    """Describe hand-body policy states separately from native grip-site states."""
    layout = [
        *(f"eef_base_{axis}" for axis in ("x", "y", "z", "qx", "qy", "qz", "qw")),
        *(f"base_world_{axis}" for axis in ("x", "y", "z", "qx", "qy", "qz", "qw")),
        "left_finger_qpos",
        "right_finger_qpos",
    ]
    result = {}
    for name, pose in (("policy_hand16", "hand_body"), ("wm_native16", "grip_site")):
        result[name] = {
            "type": f"robocasa_{pose}16",
            "source": {
                "frame_0": (
                    "offline_dataset"
                    if chunk_idx == 0
                    else "previous_chunk_native_prediction"
                )
                + (
                    ".original_policy_state"
                    if name == "policy_hand16" and chunk_idx == 0
                    else f".{pose}"
                ),
                "frames_1_20": "wan_native_prediction"
                + (".grip_to_hand_rotation" if name == "policy_hand16" else ""),
            },
            "layout": list(layout),
            "units": (["m"] * 3 + ["unitless"] * 4) * 2 + ["m"] * 2,
            "normalization": "unnormalized_native_units_before_policy_zscore",
            "quaternion_order": "xyzw",
            "eef_position_reference": "grip_site_in_base",
            "eef_orientation_reference": f"{pose}_in_base",
            "policy_consumption": "chunk_boundaries_only",
        }
    return result
