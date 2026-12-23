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

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from PIL import Image

from rehearsal.core.observation import camera_images, camera_name
from rehearsal.core.world_model_io import WorldModelContext


def _first_existing(mapping: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in mapping:
            return mapping[key]
    return None


def _to_float_tensor(value: Any) -> torch.Tensor | None:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.detach().clone().float()
    if isinstance(value, Image.Image):
        return torch.from_numpy(np.asarray(value)).float()
    if isinstance(value, np.ndarray):
        return torch.from_numpy(value.copy()).float()
    if isinstance(value, (list, tuple)) and value:
        tensors = [_to_float_tensor(item) for item in value]
        if any(tensor is None for tensor in tensors):
            return None
        return torch.stack([tensor for tensor in tensors if tensor is not None], dim=0)
    try:
        return torch.as_tensor(value, dtype=torch.float32)
    except (TypeError, ValueError):
        return None


def normalize_rollout_robot_state(value: Any) -> torch.Tensor | None:
    """Normalize one rollout robot state to the actor-facing feature vector."""
    tensor = _to_float_tensor(value)
    if tensor is None:
        return None
    while tensor.ndim > 1 and int(tensor.shape[0]) == 1:
        tensor = tensor.squeeze(0)
    if tensor.ndim == 0:
        tensor = tensor.reshape(1)
    return tensor.detach().cpu().float().contiguous()


def saros_cameras(view_metadata: Any) -> tuple[str, ...]:
    """Observation camera names of the sidecar's views, in Saros view order."""
    return tuple(camera_name(view["camera_key"]) for view in view_metadata)


def saros_view_frames(
    observation: dict[str, Any],
    *,
    cameras: tuple[str, ...],
    image_size: tuple[int, int],
) -> torch.Tensor:
    """Return one frame's Saros views as float RGB 0..255 ``[V, H, W, 3]``.

    Saros owns its input preprocessing: each named camera is resized to the
    sidecar ``image_size`` with PIL bilinear and left unchanged when it already
    has that size. No padding, cropping or channel swap.
    """
    height, width = image_size
    views = []
    for camera, image in zip(cameras, camera_images(observation, cameras)):
        array = torch.as_tensor(image).detach().cpu()
        if array.ndim == 4 and int(array.shape[0]) == 1:
            array = array[0]
        if array.ndim != 3 or array.shape[-1] != 3 or array.dtype != torch.uint8:
            raise ValueError(
                f"Saros camera {camera!r} must be one uint8 RGB [H,W,3] frame, "
                f"got {tuple(array.shape)} {array.dtype}."
            )
        if tuple(array.shape[:2]) != (height, width):
            resized = Image.fromarray(array.numpy()).resize(
                (width, height), Image.Resampling.BILINEAR
            )
            array = torch.from_numpy(np.array(resized, dtype=np.uint8))
        views.append(array.float())
    return torch.stack(views).contiguous()


def context_to_rollout_state(
    context: WorldModelContext,
    *,
    cameras: tuple[str, ...],
    image_size: tuple[int, int],
    state_keys: tuple[str, ...],
) -> dict[str, Any]:
    observations = (
        context.condition_observations[-1] if context.condition_observations else {}
    )
    state = normalize_rollout_robot_state(_first_existing(observations, state_keys))
    history_frames = torch.stack(
        [
            saros_view_frames(observation, cameras=cameras, image_size=image_size)
            for observation in context.condition_observations
        ]
    ).contiguous()
    return {
        "state": state,
        "history_frames": history_frames,
        "step_count": int(context.metadata.get("step_count", 0)),
        "task_description": context.task_description,
    }
