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

"""Chunk-anchored commanded EEF actions for the Saros models of Aloha, RoboDojo and BAJIE.

Saros reads each chunk's commanded end-effector targets relative to the
observed EEF at the last condition frame. Each arm contributes a local
position (3), the first two columns of the relative rotation (6) and
the unchanged gripper target (1), left arm first (EEF20 for two arms).

Native EEF rows are ``[x, y, z, qw, qx, qy, qz, gripper]`` in the world frame,
quaternion **w first**. Saros normalizes these raw values once, after this
transform, using the statistics in the checkpoint sidecar.
"""

from __future__ import annotations

import numpy as np

GRIPPER_UNIT = "native_gripper_position"


def quaternion_wxyz_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    """Convert ``[..., 4]`` w-first quaternions to ``[..., 3, 3]`` rotations.

    Args:
        quaternion: Quaternions ordered ``[w, x, y, z]``, the native EEF convention.

    Returns:
        The corresponding rotation matrices.

    Raises:
        ValueError: If the last axis is not length 4, or a quaternion is zero.
    """

    quaternion = np.asarray(quaternion, dtype=np.float64)
    if quaternion.shape[-1] != 4:
        raise ValueError(
            f"A quaternion must have 4 components, got {quaternion.shape[-1]}."
        )
    norm = np.linalg.norm(quaternion, axis=-1, keepdims=True)
    if not np.all(norm > 0):
        raise ValueError("A quaternion with zero norm has no rotation.")
    w, x, y, z = np.moveaxis(quaternion / norm, -1, 0)

    matrix = np.empty((*quaternion.shape[:-1], 3, 3), dtype=np.float64)
    matrix[..., 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    matrix[..., 0, 1] = 2.0 * (x * y - z * w)
    matrix[..., 0, 2] = 2.0 * (x * z + y * w)
    matrix[..., 1, 0] = 2.0 * (x * y + z * w)
    matrix[..., 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    matrix[..., 1, 2] = 2.0 * (y * z - x * w)
    matrix[..., 2, 0] = 2.0 * (x * z - y * w)
    matrix[..., 2, 1] = 2.0 * (y * z + x * w)
    matrix[..., 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return matrix


def _reference_endpose(value: np.ndarray) -> np.ndarray:
    """Validate one native EEF reference ``[arms, 8]`` in xyz/wxyz/gripper order."""
    reference = np.asarray(value, dtype=np.float64)
    if (
        reference.ndim != 2
        or reference.shape[1] != 8
        or not np.isfinite(reference).all()
    ):
        raise ValueError("An action reference must be finite [arms, 8] native EEF.")
    quaternion_wxyz_to_matrix(reference[:, 3:7])
    return reference


def endpose_to_reference_actions(
    targets: np.ndarray, reference: np.ndarray
) -> np.ndarray:
    """Encode commanded EEF targets in a single last-condition reference.

    Args:
        targets: Native ``[T, arms, 8]`` xyz/wxyz/gripper command targets.
        reference: Native ``[arms, 8]`` observed EEF at the last condition frame.

    Returns:
        Raw ``[T, 10 * arms]`` float32 actions, with unchanged target grippers.
        The world model applies the sidecar normalization after this transform.
    """
    anchor = _reference_endpose(reference)
    targets = np.asarray(targets, dtype=np.float64)
    if (
        targets.ndim != 3
        or targets.shape[1:] != anchor.shape
        or not np.isfinite(targets).all()
    ):
        raise ValueError("Command targets must be finite [T, arms, 8] native EEF.")
    inverse = quaternion_wxyz_to_matrix(anchor[:, 3:7]).transpose(0, 2, 1)
    position = np.einsum("aij,taj->tai", inverse, targets[..., :3] - anchor[:, :3])
    rotation = np.einsum(
        "aij,tajk->taik", inverse, quaternion_wxyz_to_matrix(targets[..., 3:7])
    )
    return (
        np.concatenate(
            (position, rotation[..., 0], rotation[..., 1], targets[..., 7:8]), axis=-1
        )
        .reshape(len(targets), 10 * len(anchor))
        .astype(np.float32)
    )


def endpose_xyzw(endpose: np.ndarray) -> np.ndarray:
    """A native ``[2, 8]`` EEF as ``[14]`` xyz + xyzw rows, left arm first.

    The layout of the observed EEF column (``observation.eef_pose_xyzw``)
    and of the reference the world models' chunk-anchored rows are relative to.
    """
    pose = _reference_endpose(endpose)
    return pose[:, [0, 1, 2, 4, 5, 6, 3]].reshape(14)
