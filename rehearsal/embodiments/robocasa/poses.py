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

"""RoboCasa pose packing and the grip-site / hand-body state conversion.

Native16 states (what Wan predicts and recordings hold) give the grip-site
orientation; the policy reads the original hand-body orientation.
"""

from typing import Any

import numpy as np
import torch
from scipy.spatial.transform import Rotation

HAND_TO_GRIP = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def _array(value: Any) -> np.ndarray:
    """A float64 copy the geometry below may change in place."""
    return torch.as_tensor(value).detach().cpu().to(torch.float64).numpy().copy()


def pose_matrix(pose: Any) -> np.ndarray:
    """Decode xyz/xyzw without changing the input."""
    pose = _array(pose)
    result = np.broadcast_to(np.eye(4), (*pose.shape[:-1], 4, 4)).copy()
    result[..., :3, :3] = (
        Rotation.from_quat(pose[..., 3:].reshape(-1, 4))
        .as_matrix()
        .reshape(*pose.shape[:-1], 3, 3)
    )
    result[..., :3, 3] = pose[..., :3]
    return result


def pack_pose(matrix: Any) -> np.ndarray:
    """Pack a rigid transform as xyz/xyzw with a nonnegative quaternion w."""
    matrix = np.asarray(matrix)
    shape = matrix.shape[:-2]
    quat = Rotation.from_matrix(matrix[..., :3, :3].reshape(-1, 3, 3)).as_quat(
        canonical=True
    )
    return np.concatenate((matrix[..., :3, 3], quat.reshape(*shape, 4)), axis=-1)


def native_to_policy_state(native: Any) -> np.ndarray:
    """Change grip-site orientation to the original hand-body orientation only."""
    state = _array(native)
    grip = pose_matrix(state[..., :7])
    grip[..., :3, :3] = grip[..., :3, :3] @ HAND_TO_GRIP.T
    state[..., 3:7] = pack_pose(grip)[..., 3:7]
    # The source base observable also uses mat2quat with nonnegative w.
    state[..., 10:14] = pack_pose(pose_matrix(state[..., 7:14]))[..., 3:7]
    return state.astype(np.float32)


def policy_to_native_state(policy: Any) -> np.ndarray:
    """Inverse of :func:`native_to_policy_state`: hand-body -> grip-site orientation.

    The simulator reports the policy's state (hand-body EEF orientation); the
    grip-site native16 state is what the world model and recordings use.
    """
    state = _array(policy)
    hand = pose_matrix(state[..., :7])
    hand[..., :3, :3] = hand[..., :3, :3] @ HAND_TO_GRIP
    state[..., 3:7] = pack_pose(hand)[..., 3:7]
    return state.astype(np.float32)


#: Native16: grip-site pose (xyz, xyzw), the base pose in the world (xyz at
#: 7:10, xyzw at 10:14), two fingers.
BASE_QUAT = slice(10, 14)


def yaw_only_base(native: torch.Tensor) -> torch.Tensor:
    """Keep only the heading of the predicted base orientation.

    The RoboCasa base turns about the vertical axis only, so the recorded base
    quaternion is always (0, 0, sin(yaw/2), cos(yaw/2)), its x and y exactly
    zero. A world model predicts all of native16 and returns those two with errors of
    about 3e-3, which the policy's state normalization divides by their zero
    standard deviation (+1e-6): a critic read values near +-1e3 at every
    generated step, and the policy's clipped, binned state their extreme bins.
    The quaternion is rebuilt from the predicted yaw, with w >= 0 like the
    recordings.
    """
    out = native.clone()
    qx, qy, qz, qw = native[..., BASE_QUAT].double().unbind(-1)
    yaw = torch.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    zero = torch.zeros_like(yaw)
    out[..., BASE_QUAT] = torch.stack(
        (zero, zero, torch.sin(yaw / 2), torch.cos(yaw / 2)), -1
    ).to(native.dtype)
    return out
