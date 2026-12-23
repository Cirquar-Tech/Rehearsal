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

"""Pack and split a single scheduler group of Saros requests."""

from __future__ import annotations

import os
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch

from rehearsal.serving.sglang.diffusion.execution import (
    GroupMember,
    compiled_graph_count,
    numerics_flags,
)

from ..world_model import SarosRequest
from .contract import (
    SIGNATURE_FIELDS,
    decode_views,
    quantize_frames,
    validate_wire_inputs,
)


def group_request(members: Sequence[GroupMember]) -> SarosRequest:
    """Validate a homogeneous group and batch its single-window branches."""
    if not members:
        raise ValueError("a Saros group needs at least one request")
    first = members[0].params
    for member in members:
        validate_wire_inputs(member.inputs, member.params)
        mismatched = [
            name
            for name in SIGNATURE_FIELDS
            if getattr(member.params, name) != getattr(first, name)
        ]
        if mismatched:
            raise ValueError(f"grouped Saros requests disagree on {mismatched}")
    inputs = [member.inputs for member in members]

    def stack(key: str) -> torch.Tensor:
        return torch.from_numpy(np.stack([item[key] for item in inputs]))

    views = decode_views(first.views_json)
    has_states = bool(first.has_states)
    action_mask = stack("action_valid_mask")
    if not bool(action_mask[:, int(first.condition_frames) - 1 :].all()):
        raise ValueError("planned future rollout actions must all be valid")
    return SarosRequest(
        condition_images=stack("condition_images"),
        actions=stack("actions"),
        embodiment_ids=[first.embodiment] * len(members),
        prediction_frame_length=int(first.prediction_frames),
        task_texts=[member.params.prompt for member in members],
        views=[views for _ in members],
        action_valid_mask=action_mask,
        condition_states=stack("condition_states") if has_states else None,
        state_valid_mask=stack("state_valid_mask") if has_states else None,
        action_reference_pose_xyzw=(
            [item["reference"] for item in inputs] if first.has_reference else None
        ),
    )


def rollout_outputs(
    result: Any,
    members: Sequence[GroupMember],
    info: Optional[Mapping[str, Any]] = None,
) -> list[tuple]:
    """Split one group's rollout into the per-request replies.

    Args:
        result: The group's decoded observation tensors.
        members: The group's requests, in scheduler order.
        info: Extra metadata added to every reply's info dictionary.

    Returns:
        One ``(frames, states, state_timestamps, info)`` tuple per request:
        uint8 ``[V,P,H,W,3]``, float32 ``[P,S]`` and ``[P]`` (``None`` for
        video-only models), and a metadata dictionary.
    """
    frames = quantize_frames(result.frames).numpy()
    timestamps = (
        None
        if result.state_timestamps is None
        else result.state_timestamps.detach().float().cpu()
    )
    common = {
        "group_request_ids": [member.request_id for member in members],
        "numerics": numerics_flags(),
        "compiled_graphs": compiled_graph_count(),
        "worker_pid": os.getpid(),
        **dict(info or {}),
    }
    outputs = []
    for index in range(len(members)):
        states = None
        if result.states is not None:
            states = result.states[index].detach().float().cpu().numpy()
        outputs.append(
            (
                frames[index],
                states,
                None if timestamps is None else timestamps[index].numpy(),
                {**common, "group_index": index},
            )
        )
    return outputs
