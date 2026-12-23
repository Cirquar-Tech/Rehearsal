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

"""Map the mobile policy and the native Unitree G1-D recording layout."""

from __future__ import annotations

import torch

from rehearsal.core.world_model_io import WorldModelContext

# Native states and commands both put the two grippers after all 14 joints.
# The policy interleaves each gripper with its own seven-joint arm.
_ARMS = (*range(7), 14, *range(7, 14), 15)
_STATE = (*_ARMS, 17, 18, 16)  # waist yaw, waist pitch, lift height
_COMMAND = (*range(7), *range(8, 15), 7, 15, 16, 17)


def policy_states(native: torch.Tensor) -> torch.Tensor:
    """Project recorded and imagined states into the same 19 policy channels."""
    return native[..., _STATE]


def policy_actions(commands: torch.Tensor, lift: torch.Tensor) -> torch.Tensor:
    """Reconstruct policy history using the same-row measured height label."""
    return torch.cat((commands[..., (*_ARMS, 16, 17)], lift[..., None]), dim=-1)


def wm_commands(rows: torch.Tensor, context: WorldModelContext) -> torch.Tensor:
    """Expand generated policy actions to native commands for imagined rollouts.

    The checkpoint labels lift with stationary height feedback in metres.
    Hold the lift (zero AGV command) and the independent waist pitch setpoint
    (zero velocity). Recorded history retains its original control signals.
    """
    rows = rows.detach().to(device="cpu", dtype=torch.float32)
    commands = rows.new_zeros((len(rows), 21))
    commands[:, :18] = rows[:, _COMMAND]
    commands[:, 19] = context.metadata["unitree_waist_pitch_target"]
    return commands
