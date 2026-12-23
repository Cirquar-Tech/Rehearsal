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

"""Target trajectories of the RoboCasa robot from its OSC inputs.

RoboCasa's ``osc12`` rows are ``[eef_dxyz, eef_drotvec, gripper, base_x, base_y,
base_yaw, torso, mode]``; row ``t`` is applied after frame ``t``. Native states
are ``[eef xyz/xyzw in base, base xyz/xyzw in world, finger qpos]``, where the
base frame is the ``mobilebase0_support`` body that also carries both
agentview cameras.

An arm input is a pose increment relative to the current pose: the position
adds ``clip(input) * 0.05 m`` and the rotation left-multiplies the rotation
vector ``clip(input) * 0.5 rad`` (``rehearsal.world_models.saros.core.data.osc_cumulative`` uses the
same rule). The robot reaches only a fraction of each increment, so the target
trajectory scales every increment by a fitted gain; with gain 1 it is the raw
accumulation. Base inputs are velocity commands in the base frame, applied
only in base mode. (A first-order lag on either response did not reduce the
held-out 20-step error on RoboCasa, so the response is a pure gain.)

Poses are ``[..., 4, 4]`` float64 homogeneous matrices.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = [
    "ARM_POSITION_SCALE",
    "ARM_ROTATION_SCALE",
    "ControlGains",
    "arm_target_poses",
    "axis_angle_to_matrix",
    "base_target_poses",
    "matrix_to_axis_angle",
    "pose_from_position_quaternion",
    "quaternion_xyzw_to_matrix",
]

ARM_POSITION_SCALE = 0.05
ARM_ROTATION_SCALE = 0.5
_OSC_DIM = 12


@dataclass(frozen=True)
class ControlGains:
    """Response of the robot to its OSC inputs.

    Attributes:
        arm_position: Fraction of each nominal position increment reached.
        arm_rotation: Fraction of each nominal rotation increment reached.
        base_xy: ``2x2`` map from base x/y inputs to the per-step translation
            in the base frame, metres per unit input.
        base_yaw: Per-step yaw in radians per unit yaw input.
    """

    arm_position: float = 1.0
    arm_rotation: float = 1.0
    base_xy: tuple[tuple[float, float], tuple[float, float]] = ((0.0, 0.0), (0.0, 0.0))
    base_yaw: float = 0.0

    def __post_init__(self) -> None:
        base_xy = tuple(tuple(float(v) for v in row) for row in self.base_xy)
        if len(base_xy) != 2 or any(len(row) != 2 for row in base_xy):
            raise ValueError("base_xy must be a 2x2 matrix")
        object.__setattr__(self, "base_xy", base_xy)
        for name in ("arm_position", "arm_rotation", "base_yaw"):
            object.__setattr__(self, name, float(getattr(self, name)))

    def to_dict(self) -> dict[str, object]:
        """Serializable form for the render specification."""
        return {
            "arm_position": self.arm_position,
            "arm_rotation": self.arm_rotation,
            "base_xy": [list(row) for row in self.base_xy],
            "base_yaw": self.base_yaw,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> ControlGains:
        """Inverse of :meth:`to_dict`."""
        return cls(
            arm_position=float(data["arm_position"]),
            arm_rotation=float(data["arm_rotation"]),
            base_xy=tuple(tuple(row) for row in data["base_xy"]),
            base_yaw=float(data["base_yaw"]),
        )


def quaternion_xyzw_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    """Rotation matrices ``[..., 3, 3]`` of (not necessarily unit) xyzw quaternions."""
    q = np.asarray(quaternion, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = np.moveaxis(q, -1, 0)
    return np.stack(
        [
            np.stack(
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1
            ),
            np.stack(
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1
            ),
            np.stack(
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1
            ),
        ],
        -2,
    )


def axis_angle_to_matrix(rotation_vector: np.ndarray) -> np.ndarray:
    """Rotation matrices ``[..., 3, 3]`` of rotation vectors ``[..., 3]`` (Rodrigues)."""
    v = np.asarray(rotation_vector, dtype=np.float64)
    angle = np.linalg.norm(v, axis=-1)[..., None, None]
    k = np.zeros(v.shape[:-1] + (3, 3))
    k[..., 0, 1], k[..., 0, 2] = -v[..., 2], v[..., 1]
    k[..., 1, 0], k[..., 1, 2] = v[..., 2], -v[..., 0]
    k[..., 2, 0], k[..., 2, 1] = -v[..., 1], v[..., 0]
    small = angle < 1e-12
    safe = np.where(small, 1.0, angle)
    sin_term = np.where(small, 1.0, np.sin(safe) / safe)
    cos_term = np.where(small, 0.5, (1 - np.cos(safe)) / safe**2)
    return np.eye(3) + sin_term * k + cos_term * (k @ k)


def matrix_to_axis_angle(matrix: np.ndarray) -> np.ndarray:
    """Rotation vectors ``[..., 3]`` of rotation matrices ``[..., 3, 3]``."""
    m = np.asarray(matrix, dtype=np.float64)
    cos = np.clip((np.trace(m, axis1=-2, axis2=-1) - 1) / 2, -1.0, 1.0)
    angle = np.arccos(cos)
    axis = np.stack(
        [
            m[..., 2, 1] - m[..., 1, 2],
            m[..., 0, 2] - m[..., 2, 0],
            m[..., 1, 0] - m[..., 0, 1],
        ],
        -1,
    )
    sin = np.sin(angle)
    near_pi = sin < 1e-6
    scale = np.where(near_pi, 0.5, angle / (2 * np.where(near_pi, 1.0, sin)))
    result = axis * scale[..., None]
    if np.any(near_pi & (angle > 1.0)):
        # angle ~ pi: axis from the diagonal of (R + I) / 2
        for index in zip(*np.nonzero(near_pi & (angle > 1.0))):
            sym = (m[index] + np.eye(3)) / 2
            column = int(np.argmax(np.diag(sym)))
            unit = sym[:, column] / np.sqrt(max(sym[column, column], 1e-12))
            result[index] = unit * angle[index]
    return result


def pose_from_position_quaternion(position_quaternion: np.ndarray) -> np.ndarray:
    """Homogeneous poses ``[..., 4, 4]`` from ``[..., 7]`` xyz + xyzw rows."""
    pq = np.asarray(position_quaternion, dtype=np.float64)
    pose = np.zeros(pq.shape[:-1] + (4, 4))
    pose[..., :3, :3] = quaternion_xyzw_to_matrix(pq[..., 3:7])
    pose[..., :3, 3] = pq[..., :3]
    pose[..., 3, 3] = 1.0
    return pose


def _check(anchor: np.ndarray, osc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pose = np.asarray(anchor, dtype=np.float64)
    inputs = np.asarray(osc, dtype=np.float64)
    if inputs.ndim < 2 or inputs.shape[-1] != _OSC_DIM:
        raise ValueError(f"OSC inputs must be [..., N, {_OSC_DIM}], got {inputs.shape}")
    if pose.shape != inputs.shape[:-2] + (4, 4):
        raise ValueError(
            f"Anchor poses {pose.shape} must be [..., 4, 4] matching inputs {inputs.shape}"
        )
    if not np.isfinite(inputs).all() or not np.isfinite(pose).all():
        raise ValueError("Anchors and OSC inputs must be finite")
    return pose, inputs


def arm_target_poses(
    anchor: np.ndarray,
    osc: Sequence[Sequence[float]] | np.ndarray,
    gains: ControlGains,
) -> np.ndarray:
    """Target EEF poses in the base frame after each OSC row.

    Args:
        anchor: ``[..., 4, 4]`` EEF pose in the base frame at the current frame.
        osc: ``[..., N, 12]`` inputs, the first applied after the current frame.
        gains: Response model.

    Returns:
        ``[..., N, 4, 4]`` poses; row ``j`` is the target after input ``j``.
    """
    pose, inputs = _check(anchor, osc)
    position = pose[..., :3, 3].copy()
    rotation = pose[..., :3, :3].copy()
    clipped = np.clip(inputs[..., :6], -1.0, 1.0)
    step_positions = gains.arm_position * ARM_POSITION_SCALE * clipped[..., :3]
    step_rotations = axis_angle_to_matrix(
        gains.arm_rotation * ARM_ROTATION_SCALE * clipped[..., 3:6]
    )
    out = np.zeros(inputs.shape[:-1] + (4, 4))
    out[..., 3, 3] = 1.0
    for row in range(inputs.shape[-2]):
        position = position + step_positions[..., row, :]
        rotation = step_rotations[..., row, :, :] @ rotation
        out[..., row, :3, :3] = rotation
        out[..., row, :3, 3] = position
    return out


def base_target_poses(
    anchor: np.ndarray,
    osc: Sequence[Sequence[float]] | np.ndarray,
    gains: ControlGains,
) -> np.ndarray:
    """Target base poses in the world after each OSC row.

    Base x/y/yaw inputs act only in base mode (``mode > 0``). Each step moves
    the base by its per-step translation in the current base frame, then turns
    it about its z axis.

    Args:
        anchor: ``[..., 4, 4]`` base pose in the world at the current frame.
        osc: ``[..., N, 12]`` inputs, the first applied after the current frame.
        gains: Response model.

    Returns:
        ``[..., N, 4, 4]`` poses; row ``j`` is the target after input ``j``.
    """
    pose, inputs = _check(anchor, osc)
    commands = np.where(inputs[..., 11:12] > 0, inputs[..., 7:10], 0.0)
    step_xy = commands[..., :2] @ np.asarray(gains.base_xy, dtype=np.float64).T
    step_yaw = gains.base_yaw * commands[..., 2]
    local = np.zeros(inputs.shape[:-1] + (4, 4))
    local[..., 0, 0] = local[..., 1, 1] = np.cos(step_yaw)
    local[..., 1, 0] = np.sin(step_yaw)
    local[..., 0, 1] = -local[..., 1, 0]
    local[..., :2, 3] = step_xy
    local[..., 2, 2] = local[..., 3, 3] = 1.0
    out = np.zeros(inputs.shape[:-1] + (4, 4))
    for row in range(inputs.shape[-2]):
        pose = pose @ local[..., row, :, :]
        out[..., row, :, :] = pose
    return out
