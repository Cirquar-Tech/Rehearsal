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

"""CPU forward kinematics of BAJIE's right arm, in ``arm_base_link``.

The recorded end-effector pose is the URDF's ``objects_link``: ``arm6_link``,
then the fixed ``gripper_link`` and ``objects_link`` offsets. Forward
kinematics of the recorded joint commands reproduces the recorded commanded
pose, so the policy's joint targets become the world model's end-effector
targets without inverse kinematics.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from rehearsal.embodiments.aloha_realworld.kinematics import UrdfChain

BASE_LINK = "arm_base_link"
TIP_LINK = "objects_link"
JOINTS = tuple(f"joint{i}" for i in range(1, 7))


class BAJIEKinematics:
    """End-effector poses of BAJIE's right-arm joints."""

    def __init__(self, path: str | Path) -> None:
        self.chain = UrdfChain(path, base_link=BASE_LINK, tip_link=TIP_LINK)
        if tuple(self.chain.joints) != JOINTS:
            raise ValueError(
                f"BAJIE URDF {BASE_LINK} -> {TIP_LINK} must move joint1..joint6, "
                f"got {self.chain.joints}."
            )

    def poses(self, joints: np.ndarray) -> np.ndarray:
        """``[..., 7]`` poses ``[x, y, z, qw, qx, qy, qz]`` of joints ``[..., 6]``."""
        joints = np.asarray(joints, dtype=np.float64)
        output = np.empty((*joints.shape[:-1], 7))
        for row, pose in zip(joints.reshape(-1, 6), output.reshape(-1, 7), strict=True):
            transform = self.chain.pose(row)
            pose[:3] = transform[:3, 3]
            pose[3:] = Rotation.from_matrix(transform[:3, :3]).as_quat()[[3, 0, 1, 2]]
        return output
