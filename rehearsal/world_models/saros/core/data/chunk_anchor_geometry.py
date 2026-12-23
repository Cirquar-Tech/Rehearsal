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

import numpy as np

OBSERVED_EEF_COLUMN = "observation.eef_pose_xyzw"


COMMAND_EEF_COLUMN = "action.eef_target_pose_xyzw"


LEGACY_ACTION_COLUMN = "action.step_delta_eef_legacy"


def _mask(value, rows):
    if value is None:
        return np.ones(rows, dtype=np.bool_)
    result = np.asarray(value)
    if result.dtype != np.bool_ or result.shape != (rows,):
        raise ValueError("valid_mask must be a boolean [N] array")
    return result


def decode_delta_eef_actions(actions, *, arm_count, valid_mask=None):
    """Decode unnormalized 10-channel arm blocks into local SE(3).

    Rot6D is first column followed by second column, not row-major. Invalid
    rows return identity placeholders; valid degenerate/nonfinite rows fail.
    """
    values = np.asarray(actions, dtype=np.float64)
    if (
        type(arm_count) is not int
        or arm_count < 1
        or values.ndim != 2
        or values.shape[1] < 10 * arm_count
    ):
        raise ValueError("actions must be [N,D] with D >= 10 * arm_count")
    valid = _mask(valid_mask, len(values))
    if not np.isfinite(values[valid]).all():
        raise ValueError("Valid action rows must be finite")
    result = np.broadcast_to(np.eye(4), (len(values), arm_count, 4, 4)).copy()
    blocks = values[valid, : 10 * arm_count].reshape(-1, arm_count, 10)
    first = blocks[..., 3:6].copy()
    length = np.linalg.norm(first, axis=-1, keepdims=True)
    if np.any(length < 1e-12):
        raise ValueError("Valid Rot6D first columns must be nondegenerate")
    first /= length
    second = (
        blocks[..., 6:9]
        - np.sum(first * blocks[..., 6:9], axis=-1, keepdims=True) * first
    )
    length = np.linalg.norm(second, axis=-1, keepdims=True)
    if np.any(length < 1e-12):
        raise ValueError("Valid Rot6D columns must be linearly independent")
    second /= length
    result[valid, :, :3, :3] = np.stack(
        (first, second, np.cross(first, second)), axis=-1
    )
    result[valid, :, :3, 3] = blocks[..., :3]
    return result
