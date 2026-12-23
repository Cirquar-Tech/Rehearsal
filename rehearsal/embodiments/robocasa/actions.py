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

"""The OSC12 rows RoboCasa's simulator executes for a policy's raw rows."""

from typing import Any

import torch

# OSC12 channels the simulator sends as -1 (below 0.5) or +1: gripper, base mode.
DISCRETE_OSC12_CHANNELS = (6, 11)


def executed_osc12(actions: Any) -> torch.Tensor:
    """Return the OSC12 rows RoboCasa's gym wrapper actually executes.

    ``unmap_action`` sends gripper and base mode as -1 below 0.5 and +1
    otherwise. Arm and base inputs pass unchanged; the OSC controller clips
    the arm itself.
    """
    raw = torch.as_tensor(actions).detach().cpu().float()
    executed = raw.clone()
    for channel in DISCRETE_OSC12_CHANNELS:
        executed[..., channel] = torch.where(raw[..., channel] < 0.5, -1.0, 1.0)
    return executed
