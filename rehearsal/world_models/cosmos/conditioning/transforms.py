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
#
# This file includes third-party code used under OpenMDW-1.1
# (licenses/LICENSE-OpenMDW-1.1.txt, see THIRD_PARTY_NOTICES.md).
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Portions derived from NVIDIA cosmos-framework,
# source: cosmos_framework/data/generator/action/utils/transforms.py
# This file has been modified from its original version by Cirquar Technologies.

"""Cosmos canvas, caption metadata and action/state conditioning for a serving request."""

from __future__ import annotations

import torch
import torchvision.transforms.functional as transforms_F

from rehearsal.world_models.cosmos.conditioning.action_processing import (
    pad_action_to_max_dim,
)
from rehearsal.world_models.cosmos.conditioning.duration_fps_text_timestamps import (
    DurationFPSTextTimeStamps,
)
from rehearsal.world_models.cosmos.conditioning.idle_frames_text_info import (
    IdleFramesTextInfo,
)
from rehearsal.world_models.cosmos.conditioning.json_formatter import (
    ActionPromptJsonFormatter,
)
from rehearsal.world_models.cosmos.conditioning.resolution import VIDEO_RES_SIZE_INFO
from rehearsal.world_models.cosmos.conditioning.resolution_text_info import (
    ResolutionTextInfo,
)
from rehearsal.world_models.cosmos.conditioning.scale import get_vision_data_resolution
from rehearsal.world_models.cosmos.conditioning.viewpoint_utils import ViewpointTextInfo


def _should_append_idle_frame_info(mode: object) -> bool:
    """Return whether idle-frame prompt metadata should be surfaced."""
    return mode != "inverse_dynamics"


def find_closest_target_size(h: int, w: int, resolution: str | int) -> tuple[int, int]:
    """Find the closest predefined target size for a given input resolution.

    Looks up ``VIDEO_RES_SIZE_INFO[resolution]`` and selects the aspect ratio
    whose ``H/W`` ratio is closest to the input ``h/w``.

    Args:
        h: Input height in pixels.
        w: Input width in pixels.
        resolution: Resolution tier key (e.g. ``"256"``, ``"480"``, ``"720"``).

    Returns:
        ``(target_w, target_h)`` from the predefined table.

    Raises:
        ValueError: If *resolution* is not a key in ``VIDEO_RES_SIZE_INFO``.
    """
    if isinstance(resolution, int):
        resolution = str(resolution)
    if resolution not in VIDEO_RES_SIZE_INFO:
        raise ValueError(
            f"Resolution '{resolution}' not found in VIDEO_RES_SIZE_INFO. Available: {list(VIDEO_RES_SIZE_INFO.keys())}"
        )

    candidates = VIDEO_RES_SIZE_INFO[resolution].values()
    return min(candidates, key=lambda size: abs(h / w - size[1] / size[0]))


def reflection_pad_to_target(
    data_dict: dict,
    keys: list[str],
    keep_aspect_ratio: bool,
    target_w: int,
    target_h: int,
) -> dict:
    """Resize (aspect-preserving) and reflection-pad tensors to exact target size.

    For each key in *keys*, the tensor is:

    1. Resized so its spatial dimensions fit within ``(target_h, target_w)``
       while preserving the aspect ratio (matching VFM's
       ``ResizeLargestSideAspectPreserving``).
    2. Reflection-padded (or edge-padded when the padding exceeds the spatial
       dimension) to reach exactly ``(target_h, target_w)`` (matching VFM's
       ``ReflectionPadding``).

    After processing, the following entries are added to *data_dict*:

    - ``"image_size"``: ``torch.Tensor`` of shape ``(4,)`` containing
      ``[target_h, target_w, orig_h_resized, orig_w_resized]`` where
      ``target_h/w`` is the padded canvas size and ``orig_h/w_resized``
      is the original spatial size after aspect-preserving resize (i.e.
      the content region before padding).

    Args:
        data_dict: The sample dictionary (mutated in-place).
        keys: Data-dict keys whose tensors should be resized and padded.
            Tensors must have shape ``(C, H, W)`` or ``(C, T, H, W)``.
        keep_aspect_ratio: Whether to keep the aspect ratio of the input tensor.
        target_w: Target width in pixels.
        target_h: Target height in pixels.

    Returns:
        The mutated *data_dict*.
    """
    orig_h_resized: int = 0
    orig_w_resized: int = 0

    for key in keys:
        if key not in data_dict:
            continue
        tensor = data_dict[key]
        if not isinstance(tensor, torch.Tensor):
            continue

        # Extract spatial dims
        if tensor.ndim == 3:
            orig_h, orig_w = tensor.shape[-2:]
        elif tensor.ndim == 4:
            orig_h, orig_w = tensor.shape[-2:]
        else:
            raise ValueError(
                f"Unexpected tensor ndim={tensor.ndim} for key '{key}', expected 3 or 4"
            )

        # Step 1: aspect-preserving resize to fit within (target_h, target_w)
        if keep_aspect_ratio:
            # Prevent upscaling the video by setting the upper bound of scaling_ratio to 1.0.
            scaling_ratio = min(target_w / orig_w, target_h / orig_h, 1.0)
            orig_h_resized = int(scaling_ratio * orig_h + 0.5)
            orig_w_resized = int(scaling_ratio * orig_w + 0.5)
        else:
            orig_h_resized = target_h
            orig_w_resized = target_w

        if orig_h_resized != orig_h or orig_w_resized != orig_w:
            tensor = transforms_F.resize(
                tensor,
                size=[orig_h_resized, orig_w_resized],
                interpolation=transforms_F.InterpolationMode.BICUBIC,
                antialias=True,
            )

        # Step 2: padding to exact target size (bottom and right only)
        if orig_w_resized != target_w or orig_h_resized != target_h:
            padding_right = target_w - orig_w_resized
            padding_bottom = target_h - orig_h_resized
            padding = [0, 0, padding_right, padding_bottom]

            if padding_right >= orig_w_resized or padding_bottom >= orig_h_resized:
                tensor = transforms_F.pad(tensor, padding, padding_mode="edge")
            else:
                tensor = transforms_F.pad(tensor, padding, padding_mode="reflect")

        data_dict[key] = tensor

    data_dict["image_size"] = torch.tensor(
        [target_h, target_w, orig_h_resized, orig_w_resized], dtype=torch.float
    )  # [4]

    return data_dict


class ActionTransformPipeline:
    """Render the checkpoint's training-time prompt and channel layout for inference."""

    def __init__(self, config):
        self.max_action_dim = config.model.max_action_dim
        prompt = config.prompt
        self.formatter = None
        self.postfixes = []
        if prompt.format_prompt_as_json:
            self.formatter = ActionPromptJsonFormatter(
                caption_key="ai_caption",
                append_duration_fps_timestamps=prompt.append_duration_fps_timestamps,
                float_seconds=False,
            )
            return
        if prompt.append_viewpoint_info:
            self.postfixes.append(ViewpointTextInfo())
        if prompt.append_duration_fps_timestamps:
            self.postfixes.append(
                DurationFPSTextTimeStamps(args={"num_frames_key": "video_num_frames"})
            )
        if prompt.append_resolution_info:
            self.postfixes.append(ResolutionTextInfo())
        if prompt.idle_frames.enabled:
            self.postfixes.append(IdleFramesTextInfo())

    def __call__(self, data: dict) -> dict:
        """Pad view frames and pack normalized action and state tokens into disjoint channels."""
        height, width = data["video"].shape[-2:]
        tier = get_vision_data_resolution((height, width))
        target_w, target_h = find_closest_target_size(height, width, tier)
        reflection_pad_to_target(data, ["video"], True, target_w, target_h)
        if self.formatter is not None:
            data = self.formatter(data)
        else:
            for postfix in self.postfixes:
                if isinstance(
                    postfix, IdleFramesTextInfo
                ) and not _should_append_idle_frame_info(data["mode"]):
                    continue
                postfix(data)

        action = data["action"]
        state = data.pop("state", None)
        if state is not None:
            actions, action_dim = action.shape
            states, state_dim = state.shape
            combined = action.new_zeros(actions + states, action_dim + state_dim)
            combined[:actions, :action_dim] = action
            combined[actions:, action_dim:] = state.to(action.dtype)
            action = combined
        data["action"] = pad_action_to_max_dim(action, self.max_action_dim)
        return data
