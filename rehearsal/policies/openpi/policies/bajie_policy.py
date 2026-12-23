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

"""BAJIE's mapping between Rehearsal observations and pi0.5's inputs and outputs.

The head camera uses the base slot and the right wrist uses the right-wrist
slot. The left wrist is masked. The 11 state and action channels follow
:mod:`rehearsal.embodiments.bajie.actions` and use float32 after normalization.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from openpi import transforms

from rehearsal.policies.openpi.policies.aloha_policy import rgb_image

#: Right-arm joints, gripper, base velocity and yaw rate, lift and head pitch.
BAJIE_ACTION_DIM = 11

#: Rehearsal input key -> pi0 image slot.
_SLOTS = {
    "observation/image": "base_0_rgb",
    "observation/extra_view_image": "right_wrist_0_rgb",
}


@dataclasses.dataclass(frozen=True)
class BAJIEInputs(transforms.DataTransformFn):
    """The head and right-wrist images, a masked black left wrist, the state
    and the prompt."""

    def __call__(self, data: dict) -> dict:
        images = {slot: rgb_image(data[key]) for key, slot in _SLOTS.items()}
        images["left_wrist_0_rgb"] = np.zeros_like(images["base_0_rgb"])
        inputs = {
            "image": images,
            "image_mask": {
                "base_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_,
                "left_wrist_0_rgb": np.False_,
            },
            "state": np.asarray(data["observation/state"], dtype=np.float32),
        }
        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"], dtype=np.float32)
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
        return inputs


@dataclasses.dataclass(frozen=True)
class BAJIEFloat32(transforms.DataTransformFn):
    """The normalized state and actions back in float32 (the statistics are float64)."""

    def __call__(self, data: dict) -> dict:
        result = dict(data)
        for key in ("state", "actions"):
            if key in result:
                result[key] = np.asarray(result[key], dtype=np.float32)
        return result


@dataclasses.dataclass(frozen=True)
class BAJIEOutputs(transforms.DataTransformFn):
    """The model's padded actions cut to BAJIE's 11 values."""

    def __call__(self, data: dict) -> dict:
        actions = np.asarray(data["actions"], dtype=np.float32)
        return {"actions": actions[..., :BAJIE_ACTION_DIM]}
