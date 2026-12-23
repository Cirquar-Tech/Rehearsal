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

"""Actions to control video: target trajectories, camera rigs and rendering.

Two renderers turn a chunk's action rows into its control video: the RoboCasa
mobile manipulator's (:class:`~.render.RenderSpec`, osc12 rows from the native
state) and fixed-base arms' (:class:`~.arms.ArmsRenderSpec`, chunk-anchored EEF
rows from the reference poses). A sidecar's ``render`` mapping names its
renderer; :func:`control_spec_from_dict` reads either.
"""

from typing import Any, Mapping, Union

from .arms import (
    ARMS_RENDERER,
    ArmCamera,
    ArmMount,
    ArmsRenderSpec,
    ArmsTargets,
    arms_targets,
    render_arms_control_video,
)
from .cameras import (
    GRIP_IN_HAND,
    ROBOCASA_CAMERAS,
    CameraMount,
    camera_world_poses,
    focal_length,
)
from .kinematics import (
    ARM_POSITION_SCALE,
    ARM_ROTATION_SCALE,
    ControlGains,
    arm_target_poses,
    axis_angle_to_matrix,
    base_target_poses,
    matrix_to_axis_angle,
    pose_from_position_quaternion,
    quaternion_xyzw_to_matrix,
)
from .render import RenderSpec

#: A control renderer's specification.
ControlSpec = Union[RenderSpec, ArmsRenderSpec]


def control_spec_from_dict(data: Mapping[str, Any]) -> ControlSpec:
    """The renderer a sidecar's ``render`` mapping names (RoboCasa's names none)."""
    if data.get("renderer") == ARMS_RENDERER:
        return ArmsRenderSpec.from_dict(dict(data))
    return RenderSpec.from_dict(dict(data))


__all__ = [
    "ARMS_RENDERER",
    "ARM_POSITION_SCALE",
    "ARM_ROTATION_SCALE",
    "ArmCamera",
    "ArmMount",
    "ArmsRenderSpec",
    "ArmsTargets",
    "CameraMount",
    "ControlGains",
    "ControlSpec",
    "GRIP_IN_HAND",
    "ROBOCASA_CAMERAS",
    "RenderSpec",
    "arm_target_poses",
    "arms_targets",
    "axis_angle_to_matrix",
    "base_target_poses",
    "camera_world_poses",
    "control_spec_from_dict",
    "focal_length",
    "matrix_to_axis_angle",
    "pose_from_position_quaternion",
    "quaternion_xyzw_to_matrix",
    "render_arms_control_video",
]
