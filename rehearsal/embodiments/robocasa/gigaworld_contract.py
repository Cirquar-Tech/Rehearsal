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

"""RoboCasa on GigaWorld: executed OSC12 rows and the native16 state.

The sidecar's renderer draws the OSC rows from the current native state, so
no reference is sent.
"""

from __future__ import annotations

from rehearsal.world_models.gigaworld.adapter import (
    GigaWorldAdapter,
    GigaWorldEmbodiment,
)

GIGAWORLD = GigaWorldEmbodiment(
    embodiment="robocasa",
    # The rows the simulator executes: the GigaWorld training actions.
    action_space="executed_osc12",
    action_dim=12,
    state_dim=16,
    reference_dim=0,
    adapter_class=lambda: GigaWorldAdapter,
)
