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

"""Encode the registry's cameras, native actions and states for Cosmos.

Video arrives as uint8 [V,F,H,W,3]. The conditioner consumes [3,V*F,H,W]
with camera-major ordering, [F-1,A] actions and [F,S] normalized state.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional

import torch

from ..config import CosmosConfig, CosmosEmbodiment

__all__ = [
    "build_raw_sample",
    "compute_idle_frames",
    "encode_actions",
    "encode_states",
    "native_video_to_cosmos",
]


def encode_actions(
    actions: Any, contract: CosmosEmbodiment, normalization: Any = None
) -> torch.Tensor:
    """Encode native ``[T, A]`` actions into the model's ``[T, A_enc]`` action channels.

    Args:
        actions: Native action rows.
        contract: The embodiment's Cosmos contract (segment layout).
        normalization: Optional :class:`~rehearsal.world_models.saros.world_model.schema.Normalization`
            of the native channels, applied before encoding.

    Returns:
        FP32 encoded actions.
    """
    from rehearsal.world_models.cosmos.conditioning.pose_utils import convert_rotation

    raw = torch.as_tensor(actions).float()
    if raw.ndim != 2:
        raise ValueError("actions must be [T, A]")
    if normalization is not None and normalization.kind != "identity":
        raw = normalization.normalize_tensor(raw).float()
    blocks = []
    for segment in contract.action_segments:
        block = raw[:, segment.source_start : segment.stop]
        if segment.encoding == "rotvec_to_rot6d":
            # Two steps exactly as Cosmos' frame-wise action builders do.
            matrix = convert_rotation(
                block, input_format="axisangle", output_format="matrix"
            )
            block = convert_rotation(
                matrix, input_format="matrix", output_format="rot6d"
            )
        blocks.append(torch.as_tensor(block, dtype=torch.float32))
    return torch.cat(blocks, dim=-1)


def encode_states(states: Any, state_spec: Any, field_mask: Any = None) -> torch.Tensor:
    """Encode (rot6d) and normalize native ``[F, S]`` states in FP64, returned as FP32."""
    values = torch.as_tensor(states).double()
    return state_spec.normalize_tensor(values, field_mask).float()


def compute_idle_frames(
    actions: torch.Tensor, contract: CosmosEmbodiment, fps: float, idle: Any
) -> Optional[int]:
    """Count idle frames of encoded actions with Cosmos' detector, or ``None`` if disabled."""
    if not idle.enabled or not contract.idle_detection:
        return None
    from rehearsal.world_models.cosmos.conditioning.action_spec import (
        Gripper,
        Joint,
        Pos,
        Rot,
        build_action_spec,
    )
    from rehearsal.world_models.cosmos.conditioning.pose_utils import (
        compute_idle_frames as count,
    )

    components = []
    for segment in contract.action_segments:
        if segment.idle_kind == "pos":
            components.append(Pos(dim=segment.size))
        elif segment.idle_kind == "rot":
            components.append(Rot("rot6d"))
        elif segment.idle_kind == "gripper":
            components.append(Gripper())
        else:
            components.append(Joint(n=segment.size))
    return int(
        count(
            actions,
            build_action_spec(*components),
            eps_t=idle.eps_t_per_sec / fps,
            eps_r=idle.eps_r_per_sec / fps,
            eps_g=idle.eps_g,
            joint_threshold=idle.joint_threshold_per_sec / fps,
            min_streak=idle.min_streak,
        )
    )


def native_video_to_cosmos(video: Any) -> torch.Tensor:
    """``[V, F, H, W, 3]`` uint8 -> camera-major ``[3, V*F, H, W]`` uint8."""
    video = torch.as_tensor(video)
    if video.dtype != torch.uint8 or video.ndim != 5 or video.shape[-1] != 3:
        raise ValueError("native video must be uint8 [V, F, H, W, 3]")
    views, frames, height, width, _ = video.shape
    return (
        video.permute(4, 0, 1, 2, 3)
        .reshape(3, views * frames, height, width)
        .contiguous()
    )


def build_raw_sample(sample: Mapping[str, Any], config: CosmosConfig) -> dict[str, Any]:
    """Build the Cosmos raw sample of one native sample.

    The views of ``sample`` are selected and ordered by the embodiment's
    Cosmos ``cameras``; every requested camera must be present.

    Args:
        sample: Native sample (see the module docstring).
        config: The checkpoint's Cosmos configuration.

    Returns:
        The dictionary ``ActionTransformPipeline`` consumes.

    Raises:
        ValueError: The sample does not match the configured window or views.
    """
    embodiment_id = int(sample["embodiment_id"])
    embodiment = config.embodiment(embodiment_id)
    contract = config.cosmos_embodiment(embodiment_id)
    temporal = config.temporal
    video = torch.as_tensor(sample["video"])
    if video.shape[1] != temporal.num_frames:
        raise ValueError(
            f"sample has {video.shape[1]} frames, the window has {temporal.num_frames}"
        )
    if (
        int(sample.get("condition_frame_length", temporal.condition_frames))
        != temporal.condition_frames
    ):
        raise ValueError("sample condition length disagrees with the configuration")
    keys = [view["camera_key"] for view in sample["views"]]
    try:
        order = [keys.index(camera) for camera in contract.cameras]
    except ValueError as error:
        raise ValueError(
            f"sample views {keys} lack a camera of {list(contract.cameras)}"
        ) from error
    video = video[order]
    if tuple(video.shape[2:4]) != contract.per_view_size:
        raise ValueError(
            f"views are {tuple(video.shape[2:4])}, expected {contract.per_view_size}"
        )

    valid = torch.as_tensor(sample["action_valid_mask"], dtype=torch.bool)
    if not bool(valid.all()):
        raise ValueError(
            "Cosmos action streams have no validity mask; all transitions must be valid"
        )
    action = encode_actions(
        sample["actions"], contract, embodiment.action.normalization
    )
    fps = float(embodiment.fps)
    raw: dict[str, Any] = {
        "ai_caption": sample["task_text"],
        "video": native_video_to_cosmos(video),
        "action": action,
        "conditioning_fps": torch.tensor(fps, dtype=torch.long),
        "mode": temporal.mode,
        "domain_id": torch.tensor(contract.domain_id, dtype=torch.long),
        "viewpoint": contract.viewpoint,
    }
    idle = compute_idle_frames(action, contract, fps, config.prompt.idle_frames)
    if idle is not None:
        raw["idle_frames"] = torch.tensor(idle, dtype=torch.long)
    if config.state_stream:
        if not bool(
            torch.as_tensor(sample["state_valid_mask"], dtype=torch.bool).all()
        ):
            raise ValueError("Cosmos state streams require every state frame")
        raw["state"] = encode_states(
            sample["states"], embodiment.state, sample.get("state_field_mask")
        )
    if len(contract.cameras) > 1:
        raw.update(
            enable_per_camera_vae_encoding=True,
            sample_n_views=len(contract.cameras),
            num_video_frames_per_view=temporal.num_frames,
            video_num_frames=temporal.num_frames,
        )
    if contract.view_description:
        raw["additional_view_description"] = contract.view_description
    return raw
