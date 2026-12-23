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

OSC_CUMULATIVE_ADAPTER_KIND = "osc_cumulative_anchor_v1"


DEFAULT_POSITION_SCALE = (0.05, 0.05, 0.05)


DEFAULT_ROTATION_SCALE = (0.5, 0.5, 0.5)


def _quaternion_xyzw_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    quaternion = np.asarray(quaternion, dtype=np.float64)
    if quaternion.ndim < 1 or quaternion.shape[-1] != 4:
        raise ValueError("quaternion_xyzw values must have shape [..., 4].")
    if not np.isfinite(quaternion).all():
        raise ValueError("quaternion_xyzw values must be finite.")
    norm = np.linalg.norm(quaternion, axis=-1, keepdims=True)
    if np.any(norm < 1e-12):
        raise ValueError("quaternion_xyzw values must have non-zero norm.")
    x, y, z, w = np.moveaxis(quaternion / norm, -1, 0)
    result = np.empty(quaternion.shape[:-1] + (3, 3), dtype=np.float64)
    result[..., 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    result[..., 0, 1] = 2.0 * (x * y - z * w)
    result[..., 0, 2] = 2.0 * (x * z + y * w)
    result[..., 1, 0] = 2.0 * (x * y + z * w)
    result[..., 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    result[..., 1, 2] = 2.0 * (y * z - x * w)
    result[..., 2, 0] = 2.0 * (x * z - y * w)
    result[..., 2, 1] = 2.0 * (y * z + x * w)
    result[..., 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return result


def _axis_angle_to_matrix(axis_angle: np.ndarray) -> np.ndarray:
    axis_angle = np.asarray(axis_angle, dtype=np.float64)
    if axis_angle.ndim < 1 or axis_angle.shape[-1] != 3:
        raise ValueError("axis_angle values must have shape [..., 3].")
    if not np.isfinite(axis_angle).all():
        raise ValueError("axis_angle values must be finite.")
    theta_squared = np.sum(axis_angle * axis_angle, axis=-1, keepdims=True)
    theta = np.sqrt(theta_squared)
    small = theta_squared < 1e-12
    # Convert through a unit quaternion. The Taylor branch keeps the zero
    # rotation well conditioned without dividing by an artificial epsilon.
    scale = np.where(
        small,
        0.5 - theta_squared / 48.0 + theta_squared * theta_squared / 3840.0,
        np.sin(0.5 * theta) / np.where(small, 1.0, theta),
    )
    quaternion = np.concatenate((axis_angle * scale, np.cos(0.5 * theta)), axis=-1)
    return _quaternion_xyzw_to_matrix(quaternion)
