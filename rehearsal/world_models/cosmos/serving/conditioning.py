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

"""RoboCasa Cosmos3 conditioning from raw branch inputs.

* actions: OSC12 policy order ``[eef_pos3, eef_rotvec3, gripper, base_motion4,
  control_mode]`` -> 15-D stream ``[base_motion4, control_mode, eef_pos3,
  eef_rot6d6, gripper]`` (``base_encoding="raw"``, no normalization);
* idle frames: ``compute_idle_frames`` on the 15-D stream with the dataset's
  per-second thresholds at the clip fps;
* caption: ``ActionPromptJsonFormatter`` JSON, serialized with ``json.dumps``,
  wrapped by the tokenizer's chat template, then EOS and ``<|vision_start|>``;
* state: native16 -> 20-D (quaternions to rot6d) z-scored with the package
  statistics; predictions go back through ``decode_state``;
* payload ``[a_1..a_N | s_0..s_N]`` ``[2N+1, max_action_dim]``: actions in the
  first 15 columns of the first ``N`` rows, states in the next 20 columns of the
  last ``N+1`` rows (``raw_action_dim = 35``).

Uses the local Cosmos conditioning functions.
"""

from __future__ import annotations

import json
import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch

#: OSC12 policy order -> official RoboCasa action order.
OSC12_TO_OFFICIAL = (7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6)
#: ``BaseActionLeRobotDataset`` idle-detection thresholds (per second / unitless).
IDLE_EPS_T_PER_SEC = 5e-3
IDLE_EPS_R_PER_SEC = math.radians(1.5)
IDLE_EPS_G = 1e-2
IDLE_JOINT_THRESHOLD_PER_SEC = 5e-3
IDLE_MIN_STREAK = 3


def action_stream(actions_osc12: np.ndarray | torch.Tensor) -> torch.Tensor:
    """OSC12 actions ``[N,12]`` -> float32 15-D action stream ``[N,15]``."""
    from rehearsal.world_models.cosmos.conditioning.pose_utils import convert_rotation

    raw = torch.as_tensor(np.asarray(actions_osc12), dtype=torch.float32)
    if raw.ndim != 2 or raw.shape[1] != 12:
        raise ValueError(f"actions must be OSC12 [N,12], got {tuple(raw.shape)}")
    raw = raw[:, list(OSC12_TO_OFFICIAL)]
    matrix = convert_rotation(
        raw[:, 8:11], input_format="axisangle", output_format="matrix"
    )
    rot6d = convert_rotation(matrix, input_format="matrix", output_format="rot6d")
    arm = torch.cat([raw[:, 5:8], rot6d, raw[:, 11:12]], dim=-1)
    return torch.cat([raw[:, 0:4], raw[:, 4:5], arm], dim=-1)


def idle_frames(stream: torch.Tensor, fps: float) -> int | None:
    """Idle frames of a 15-D action stream, as the dataset counts them."""
    from rehearsal.world_models.cosmos.conditioning.action_spec import (
        Gripper,
        Pos,
        Rot,
        build_action_spec,
    )
    from rehearsal.world_models.cosmos.conditioning.pose_utils import (
        compute_idle_frames,
    )

    spec = build_action_spec(Pos(dim=4), Gripper(), Pos(), Rot("rot6d"), Gripper())
    try:
        count = compute_idle_frames(
            stream,
            spec,
            eps_t=IDLE_EPS_T_PER_SEC / fps,
            eps_r=IDLE_EPS_R_PER_SEC / fps,
            eps_g=IDLE_EPS_G,
            joint_threshold=IDLE_JOINT_THRESHOLD_PER_SEC / fps,
            min_streak=IDLE_MIN_STREAK,
        )
    except (ValueError, TypeError):
        return None
    return int(count)


def caption(
    task: str,
    stream: torch.Tensor,
    contract: Mapping[str, Any],
) -> str:
    """The JSON caption string the model was trained on for this branch."""
    from rehearsal.world_models.cosmos.conditioning.json_formatter import (
        ActionPromptJsonFormatter,
    )

    settings = contract["caption"]
    frames = int(contract["chunk_length"]) + 1
    height, width = int(contract["height"]), int(contract["width"])
    data: dict[str, Any] = {
        "ai_caption": task,
        "viewpoint": settings["viewpoint"],
        "video": torch.empty((3, frames * len(contract["views"]), 1, 1)),
        "video_num_frames": frames,
        "conditioning_fps": torch.tensor(int(contract["fps"]), dtype=torch.long),
        "image_size": torch.tensor([height, width, height, width]),
        "action": stream,
        "mode": "forward_dynamics",
        "additional_view_description": settings["additional_view_description"],
    }
    if settings["append_idle_frames"]:
        count = idle_frames(stream, float(contract["fps"]))
        if count is not None:
            data["idle_frames"] = torch.tensor(count, dtype=torch.long)
    formatter = ActionPromptJsonFormatter(
        append_duration_fps_timestamps=settings["append_duration_fps_timestamps"]
    )
    value = formatter(data)["ai_caption"]
    return value if isinstance(value, str) else json.dumps(value)


def special_token_ids(tokenizer: Any) -> tuple[int, int]:
    """``(eos, start_of_generation)`` token IDs."""
    eos = tokenizer.eos_token_id
    start = tokenizer.convert_tokens_to_ids("<|vision_start|>")
    if eos is None or start is None or start == tokenizer.unk_token_id:
        raise ValueError("the tokenizer lacks EOS or <|vision_start|>")
    return int(eos), int(start)


def text_token_ids(text: str, tokenizer: Any) -> list[int]:
    """Chat-templated caption tokens followed by EOS and ``<|vision_start|>``."""
    from rehearsal.world_models.cosmos.conditioning.tokenizer import tokenize_caption

    ids = list(
        tokenize_caption(text, tokenizer, is_video=False, use_system_prompt=False)
    )
    eos, start = special_token_ids(tokenizer)
    return ids + [eos, start]


def _stats(contract: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    stats = contract["state_stats"]
    mean = torch.tensor(stats["mean"], dtype=torch.float64)
    std = torch.tensor(stats["std"], dtype=torch.float64).clamp_min(
        contract["state_std_floor"]
    )
    return {"mean": mean, "std": std}


def encode_state(
    native16: np.ndarray | torch.Tensor, contract: Mapping[str, Any]
) -> torch.Tensor:
    """native16 ``[16]`` -> normalized float32 20-D state ``[20]``.

    ``encode_native16_state`` then ``normalize_state`` of
    ``robocasa_lerobot_dataset`` (rewritten here so the server does not import
    the LeRobot reader).
    """
    from rehearsal.world_models.cosmos.conditioning.pose_utils import convert_rotation

    n = torch.as_tensor(np.asarray(native16), dtype=torch.float64).reshape(1, 16)
    grip = convert_rotation(n[:, 3:7], input_format="quat_xyzw", output_format="rot6d")
    base = convert_rotation(
        n[:, 10:14], input_format="quat_xyzw", output_format="rot6d"
    )
    state20 = torch.cat([n[:, 0:3], grip, n[:, 7:10], base, n[:, 14:16]], dim=-1)
    stats = _stats(contract)
    return ((state20.double() - stats["mean"]) / stats["std"]).float()[0]


def decode_states(rows: torch.Tensor, contract: Mapping[str, Any]) -> torch.Tensor:
    """Normalized 20-D states ``[K,20]`` -> float64 native16 ``[K,16]`` (``decode_state``)."""
    from rehearsal.world_models.cosmos.conditioning.pose_utils import convert_rotation

    stats = _stats(contract)
    s = rows.double().cpu() * stats["std"] + stats["mean"]
    grip = convert_rotation(s[:, 3:9], input_format="rot6d", output_format="quat_xyzw")
    base = convert_rotation(
        s[:, 12:18], input_format="rot6d", output_format="quat_xyzw"
    )
    return torch.cat([s[:, 0:3], grip, s[:, 9:12], base, s[:, 18:20]], dim=-1)


def payload(
    stream: torch.Tensor, state20: torch.Tensor, contract: Mapping[str, Any]
) -> torch.Tensor:
    """Clean payload ``[2N+1, max_action_dim]``; rows ``N+1..2N`` are noise slots."""
    chunk = int(contract["chunk_length"])
    width = int(contract["max_action_dim"])
    a_dim, s_dim = int(contract["action_stream_dim"]), int(contract["state_stream_dim"])
    if tuple(stream.shape) != (chunk, a_dim):
        raise ValueError(
            f"action stream must be [{chunk},{a_dim}], got {tuple(stream.shape)}"
        )
    out = torch.zeros((2 * chunk + 1, width), dtype=torch.float32)
    out[:chunk, :a_dim] = stream
    out[chunk:, a_dim : a_dim + s_dim] = state20.float()
    return out


def raw_payload_dim(contract: Mapping[str, Any]) -> int:
    """Real payload columns (actions plus states); the rest is zero padding."""
    return int(contract["action_stream_dim"]) + int(contract["state_stream_dim"])


def seeded_normal(shape: Sequence[int], seed: int) -> torch.Tensor:
    """``cosmos_framework.utils.misc.arch_invariant_rand`` on the CPU (float32)."""
    rng = np.random.RandomState(seed)
    return torch.from_numpy(rng.standard_normal(tuple(shape)).astype(np.float32))
