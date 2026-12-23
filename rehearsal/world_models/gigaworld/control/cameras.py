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

"""Camera rig of the RoboCasa PandaOmron robot.

The renderer uses RoboCasa's default ``CAM_CONFIGS`` with fixed cameras. Both
agentviews hang on ``mobilebase0_support``, whose origin is the
``mobilebase0_center`` site that defines the native state's base frame; the
eye-in-hand camera hangs on ``robot0_right_hand``.

Cameras follow the MuJoCo convention: the camera looks along its local -z axis,
with +x to the right and +y up in the image.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kinematics import quaternion_xyzw_to_matrix

__all__ = [
    "GRIP_IN_HAND",
    "ROBOCASA_CAMERAS",
    "CameraMount",
    "camera_world_poses",
    "focal_length",
]


@dataclass(frozen=True)
class CameraMount:
    """A camera rigidly mounted on the robot.

    Attributes:
        name: View name in the embodiment (``left``, ``right``, ``wrist``).
        parent: ``"base"`` (the native base frame) or ``"hand"`` (the hand body).
        position: Camera position in the parent frame, metres.
        quaternion_wxyz: Camera orientation in the parent frame (MuJoCo order).
        fovy_degrees: Vertical field of view of the square image.
    """

    name: str
    parent: str
    position: tuple[float, float, float]
    quaternion_wxyz: tuple[float, float, float, float]
    fovy_degrees: float

    def __post_init__(self) -> None:
        if self.parent not in ("base", "hand"):
            raise ValueError(
                f"Camera parent must be 'base' or 'hand', got {self.parent!r}"
            )

    def local_pose(self) -> np.ndarray:
        """``[4, 4]`` camera pose in its parent frame."""
        w, x, y, z = self.quaternion_wxyz
        pose = np.eye(4)
        pose[:3, :3] = quaternion_xyzw_to_matrix(np.array([x, y, z, w]))
        pose[:3, 3] = self.position
        return pose

    def to_dict(self) -> dict[str, object]:
        """Serializable form for the render specification."""
        return {
            "name": self.name,
            "parent": self.parent,
            "position": list(self.position),
            "quaternion_wxyz": list(self.quaternion_wxyz),
            "fovy_degrees": self.fovy_degrees,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> CameraMount:
        """Inverse of :meth:`to_dict`."""
        return cls(
            name=str(data["name"]),
            parent=str(data["parent"]),
            position=tuple(float(v) for v in data["position"]),
            quaternion_wxyz=tuple(float(v) for v in data["quaternion_wxyz"]),
            fovy_degrees=float(data["fovy_degrees"]),
        )


def _grip_in_hand() -> np.ndarray:
    # Panda gripper: right_gripper body turned -90 deg about z, grip site 0.097 m ahead.
    pose = np.eye(4)
    pose[:3, :3] = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    pose[:3, 3] = (0.0, 0.0, 0.097)
    return pose


#: Grip-site pose in the hand body; the native EEF pose is this site's pose.
GRIP_IN_HAND = _grip_in_hand()

#: RoboCasa default cameras in embodiment view order.
ROBOCASA_CAMERAS = (
    CameraMount(
        "left",
        "base",
        (-0.5, 0.35, 1.05),
        (0.55623853, 0.29935253, -0.37678665, -0.6775092),
        60.0,
    ),
    CameraMount(
        "right",
        "base",
        (-0.5, -0.35, 1.05),
        (
            0.6775091886520386,
            0.3767866790294647,
            -0.2993525564670563,
            -0.55623859167099,
        ),
        60.0,
    ),
    CameraMount(
        "wrist", "hand", (0.05, 0.0, 0.0), (0.0, 0.707107, 0.707107, 0.0), 75.0
    ),
)


def focal_length(fovy_degrees: float, size: int) -> float:
    """Focal length in pixels of a square ``size`` image with vertical FOV ``fovy``."""
    return (size / 2) / np.tan(np.radians(fovy_degrees) / 2)


def camera_world_poses(
    mount: CameraMount, base_world: np.ndarray, eef_base: np.ndarray
) -> np.ndarray:
    """World poses ``[N, 4, 4]`` of a camera along a base and EEF trajectory.

    Args:
        mount: The camera.
        base_world: ``[N, 4, 4]`` base poses in the world.
        eef_base: ``[N, 4, 4]`` grip-site poses in the base frame.

    Returns:
        ``[N, 4, 4]`` camera poses in the world.
    """
    local = mount.local_pose()
    if mount.parent == "base":
        return np.asarray(base_world) @ local
    hand_from_grip = np.linalg.inv(GRIP_IN_HAND)
    return np.asarray(base_world) @ np.asarray(eef_base) @ hand_from_grip @ local
