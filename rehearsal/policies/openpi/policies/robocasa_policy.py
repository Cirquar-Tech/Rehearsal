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

"""RoboCasa pi0.5 input and output transforms.

The policy pads state/actions before z-score normalization, uses
left external / wrist / right external in the three policy slots, and returns
OSC12. These transforms do not convert grip-site states or OSC controller goals.
"""

import dataclasses

import numpy as np
from openpi import transforms

CAMERA_KEYS = {
    "observation/image": "base_0_rgb",
    "observation/wrist_image": "left_wrist_0_rgb",
    "observation/right_image": "right_wrist_0_rgb",
}


@dataclasses.dataclass(frozen=True)
class RoboCasaInputs(transforms.DataTransformFn):
    """Map original RGB views and hand-body state16 into padded pi0.5 inputs."""

    def __call__(self, data: dict) -> dict:
        images = {}
        for source, target in CAMERA_KEYS.items():
            image = np.asarray(data[source])
            if image.shape == (1, 224, 224, 3):
                image = image[0]
            images[target] = image.copy()
        result = {
            "image": images,
            "image_mask": dict.fromkeys(images, np.True_),
            "state": transforms.pad_to_dim(np.asarray(data["observation/state"]), 32),
            "prompt": data["prompt"],
        }
        if "actions" in data:
            result["actions"] = transforms.pad_to_dim(np.asarray(data["actions"]), 32)
        return result


@dataclasses.dataclass(frozen=True)
class RoboCasaOutputs(transforms.DataTransformFn):
    """Return the original unnormalized OSC12 controls without clipping."""

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"])[:, :12].copy()}
