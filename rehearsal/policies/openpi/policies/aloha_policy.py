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

"""Mapping between REHEARSAL observations and pi0 for Aloha and Unitree G1-D.

All three of pi0's camera slots hold a real image:
the head camera (``observation/image``) and the left and right wrists
(``observation/wrist_image``, ``observation/extra_view_image``; the policy
selects them by camera name, ``openpi.cameras``). The checkpoints were
trained with all three, so a missing view is an error, not a masked slot.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
from openpi import transforms

#: REHEARSAL input key -> pi0 image slot.
_SLOTS = {
    "observation/image": "base_0_rgb",
    "observation/wrist_image": "left_wrist_0_rgb",
    "observation/extra_view_image": "right_wrist_0_rgb",
}


def rgb_image(value: Any) -> np.ndarray:
    """An ``[H, W, 3]`` uint8 image from ``[1, ...]``, ``[3, H, W]`` or float."""
    image = np.asarray(value)
    if image.ndim == 4 and image.shape[0] == 1:
        image = image[0]
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.ndim == 3 and image.shape[0] == 3:
        image = np.transpose(image, (1, 2, 0))
    return image


@dataclasses.dataclass(frozen=True)
class ThreeViewInputs(transforms.DataTransformFn):
    """The three camera images, their masks, the state and the prompt."""

    def __call__(self, data: dict) -> dict:
        images = {slot: rgb_image(data[key]) for key, slot in _SLOTS.items()}
        inputs: dict[str, Any] = {
            "image": images,
            "image_mask": dict.fromkeys(images, np.True_),
            "state": np.asarray(data["observation/state"]),
        }
        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"])
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
        return inputs


@dataclasses.dataclass(frozen=True)
class DualArmOutputs(transforms.DataTransformFn):
    """Trim the model's padded actions to the policy's command width."""

    action_dim: int

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"])[..., : self.action_dim]}
