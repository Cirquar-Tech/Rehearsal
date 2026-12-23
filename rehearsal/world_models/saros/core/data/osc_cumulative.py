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

"""Delta-EEF actions accumulated from OSC inputs, relative to a clip's last condition.

An OSC input is a per-step pose increment. Its recorded controller target also
depends on poses reached later, which a world model cannot know when it is
handed a whole chunk. These actions therefore use only the inputs and the
condition states, so training and imagination encode identical rows:

* Future rows start at the last condition frame's EEF pose and add each input
  to the preceding result, with the base frozen at that frame.
* Historical rows add one input to the EEF pose observed at their own frame and
  express the result relative to the same reference.

Native states are ``[eef xyz/xyzw in base, base xyz/xyzw in world, gripper]``.
OSC rows are ``[eef_dxyz, eef_drotvec, gripper, base_x_y_yaw_torso, mode]``.
"""

from __future__ import annotations

import numpy as np

from .action_adapters import (
    DEFAULT_POSITION_SCALE,
    DEFAULT_ROTATION_SCALE,
    OSC_CUMULATIVE_ADAPTER_KIND,
    _axis_angle_to_matrix,
    _quaternion_xyzw_to_matrix,
)

OSC_INPUT_DIM = 12
OSC_CUMULATIVE_ACTION_DIM = 15
_NATIVE_STATE_DIM = 16
_INPUT_SCALE = np.asarray(
    (*DEFAULT_POSITION_SCALE, *DEFAULT_ROTATION_SCALE), dtype=np.float64
)

__all__ = [
    "OSC_CUMULATIVE_ACTION_DIM",
    "OSC_CUMULATIVE_ADAPTER_KIND",
    "OSC_INPUT_DIM",
    "encode_osc_cumulative_actions",
]


def _pose(position_quaternion: np.ndarray) -> np.ndarray:
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = _quaternion_xyzw_to_matrix(position_quaternion[3:7])
    pose[:3, 3] = position_quaternion[:3]
    return pose


def _advance(pose: np.ndarray, osc: np.ndarray) -> np.ndarray:
    """Apply one clipped OSC input: add the position, left-multiply the rotation."""
    delta = np.clip(osc[:6], -1.0, 1.0) * _INPUT_SCALE
    result = np.eye(4, dtype=np.float64)
    result[:3, 3] = pose[:3, 3] + delta[:3]
    result[:3, :3] = _axis_angle_to_matrix(delta[3:]) @ pose[:3, :3]
    return result


def _encode_row(relative: np.ndarray, osc: np.ndarray) -> np.ndarray:
    return np.concatenate((relative[:3, 3], relative[:3, 0], relative[:3, 1], osc[6:]))


def encode_osc_cumulative_actions(
    osc, states, *, condition_frame_length, valid_mask=None
):
    """Encode FP32 ``[N,15]`` rows ``[position, rot6d, gripper, base and torso, mode]``.

    Args:
        osc: Executed OSC inputs ``[N,12]``. Row ``t`` follows frame ``t``.
        states: Native states ``[M,16]`` holding at least the condition frames.
        condition_frame_length: ``C``; frame ``C-1`` is the reference, rows before
            it are historical and the rest are accumulated.
        valid_mask: Optional boolean ``[N]``. Invalid rows are all zero and are
            not accumulated.

    Returns:
        Unnormalized actions. Only ``states[:C]`` are read.

    Raises:
        ValueError: The shapes disagree or a valid row is not finite.
    """
    inputs = np.asarray(osc, dtype=np.float64)
    native = np.asarray(states, dtype=np.float64)
    condition = condition_frame_length
    if inputs.ndim != 2 or inputs.shape[1] != OSC_INPUT_DIM:
        raise ValueError("OSC inputs must have shape [N,12]")
    if (
        type(condition) is not int
        or condition < 1
        or native.ndim != 2
        or native.shape[1] != _NATIVE_STATE_DIM
        or len(native) < condition
        or len(inputs) < condition - 1
    ):
        raise ValueError(
            "Native states [M,16] must cover the condition frames and their rows"
        )
    valid = (
        np.ones(len(inputs), dtype=bool)
        if valid_mask is None
        else np.asarray(valid_mask)
    )
    if valid.dtype != np.bool_ or valid.shape != (len(inputs),):
        raise ValueError("OSC valid_mask must be boolean [N]")
    if (
        not np.isfinite(native[condition - 1]).all()
        or not np.isfinite(inputs[valid]).all()
    ):
        raise ValueError("Valid OSC rows and the reference state must be finite")

    result = np.zeros((len(inputs), OSC_CUMULATIVE_ACTION_DIM), dtype=np.float32)
    anchor_local = _pose(native[condition - 1, :7])
    anchor_world = _pose(native[condition - 1, 7:14]) @ anchor_local
    world_to_anchor = np.linalg.inv(anchor_world)
    for row in np.flatnonzero(valid[: condition - 1]):
        if not np.isfinite(native[row]).all():
            raise ValueError("Valid historical OSC rows need finite states")
        target = _pose(native[row, 7:14]) @ _advance(
            _pose(native[row, :7]), inputs[row]
        )
        result[row] = _encode_row(world_to_anchor @ target, inputs[row])
    local_to_anchor = np.linalg.inv(anchor_local)
    current = anchor_local
    for row in range(condition - 1, len(inputs)):
        if valid[row]:
            current = _advance(current, inputs[row])
            result[row] = _encode_row(local_to_anchor @ current, inputs[row])
    if not np.isfinite(result).all():
        raise ValueError("OSC cumulative encoding overflowed FP32")
    return result
