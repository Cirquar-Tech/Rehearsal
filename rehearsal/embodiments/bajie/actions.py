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

"""BAJIE's policy rows, its native state, and the rows its world models read.

The policy acts in ``joint11``: the six right-arm joint targets (absolute, after
OpenPI's output transforms add the current joints), the gripper, the base's
forward velocity and yaw rate, the lift velocity and the head-pitch velocity.
It reads the state11 of the same schema, taken from the 28-value native state
the world models predict.

``eef_body12`` is a pure map of those rows: the joint targets' end-effector pose
in ``arm_base_link`` by URDF forward kinematics (``[x, y, z, qw, qx, qy, qz]``),
then the gripper and the four body commands unchanged. A world-model adapter
expresses the pose relative to the branch's observed end-effector pose and fills
the sidecar's action fields by name (:func:`action_columns`).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from rehearsal.embodiments.aloha_realworld.actions import endpose_to_reference_actions

#: The policy's action row.
POLICY_ACTIONS = (
    *(f"joint{i}" for i in range(1, 7)),
    "right_gripper",
    "body_vx",
    "body_wz",
    "body_height_velocity",
    "head_camera_pitch_velocity",
)
#: The policy's state row.
POLICY_STATE = (
    *(f"joint{i}" for i in range(1, 7)),
    "right_gripper",
    "body_vx",
    "body_wz",
    "body_height",
    "head_camera_pitch",
)
#: The native-state entries of the policy state, in its order: the joints,
#: the gripper, the forward body velocity, the yaw rate, the body height and
#: the head pitch.
POLICY_STATE_INDICES = (8, 9, 10, 11, 12, 13, 7, 20, 23, 24, 26)
#: Width of the native state (the Saros sidecar's ``bajie`` state).
NATIVE_STATE_DIM = 28
GRIPPER_UNIT = "native_gripper_ratio"

#: Sidecar action fields a policy row fills, by name: their columns in the
#: anchored command row ``[position 3, rot6d 6, gripper, vx, 0, 0, yaw rate,
#: lift velocity, head-pitch velocity]``. The base moves only forward and turns.
ACTION_SOURCES: Mapping[str, tuple[int, int]] = {
    "right_command_delta_position_local": (0, 3),
    "right_command_delta_rotation_rot6d": (3, 6),
    "right_gripper_command": (9, 1),
    "body_velocity": (10, 3),
    "body_yaw_velocity": (13, 1),
    "body_height_velocity": (14, 1),
    "head_camera_pitch_velocity": (15, 1),
}
#: The fields every BAJIE world model reads: the right arm's anchored command.
ARM_FIELDS = (
    "right_command_delta_position_local",
    "right_command_delta_rotation_rot6d",
    "right_gripper_command",
)


def action_columns(action: Mapping[str, Any]) -> np.ndarray:
    """The command-row columns of each entry of a sidecar action spec, in order.

    Every field must be one a policy row fills (:data:`ACTION_SOURCES`), at its
    size, and the fields must tile the action from 0. A field without a source
    (the policy commands nothing like it) is an error; a policy command
    without a field (the lift and head-pitch velocities of a sidecar that
    names neither) is left out.

    Raises:
        ValueError: A field is unknown, has the wrong size or gripper unit,
            the fields do not tile ``action["dim"]``, or a required field is missing.
    """
    fields = sorted(action["fields"], key=lambda field: field["start"])
    columns, start = [], 0
    for field in fields:
        name = field["name"]
        if name not in ACTION_SOURCES:
            raise ValueError(
                f"BAJIE policies fill no world-model action field {name!r}; "
                f"they fill {sorted(ACTION_SOURCES)}."
            )
        if name == "right_gripper_command" and field.get("unit") != GRIPPER_UNIT:
            raise ValueError(f"BAJIE {name} must use unit {GRIPPER_UNIT!r}.")
        first, size = ACTION_SOURCES[name]
        if field["size"] != size or field["start"] != start:
            raise ValueError(
                f"BAJIE action field {name!r} must have size {size} at {start}."
            )
        columns.extend(range(first, first + size))
        start += size
    missing = [name for name in ARM_FIELDS if name not in {f["name"] for f in fields}]
    if missing or start != action["dim"]:
        raise ValueError(
            f"BAJIE world-model actions must tile {action['dim']} values and hold "
            f"{list(ARM_FIELDS)}; missing {missing}."
        )
    return np.asarray(columns)


def eef_body_rows(poses: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """``eef_body12`` rows of policy ``actions`` ``[..., 11]`` whose joint
    targets have the end-effector ``poses`` ``[..., 7]`` (xyz, wxyz)."""
    return np.concatenate((poses, actions[..., 6:]), axis=-1).astype(np.float32)


def anchored_actions(
    rows: np.ndarray, native: np.ndarray, columns: np.ndarray
) -> np.ndarray:
    """World-model actions ``[T, len(columns)]`` of ``eef_body12`` rows ``[T, 12]``.

    The end-effector targets are expressed relative to the observed pose of
    the ``native`` state (the chunk's last condition frame): local position,
    the first two columns of the relative rotation, and the target gripper.
    The body commands pass through; the base's lateral and vertical
    velocities are zero.
    """
    rows = np.asarray(rows, dtype=np.float64)
    # Native pose: x, y, z, qx, qy, qz, qw, gripper -> x, y, z, qw, qx, qy, qz, gripper.
    reference = np.asarray(native, dtype=np.float64)[[0, 1, 2, 6, 3, 4, 5, 7]]
    arm = endpose_to_reference_actions(rows[:, None, :8], reference[None])
    zero = np.zeros((len(rows), 2))
    command = np.concatenate((arm, rows[:, 8:9], zero, rows[:, 9:12]), axis=-1)
    return command[:, columns].astype(np.float32)
