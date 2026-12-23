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

"""RoboCasa on Cosmos3: executed OSC12 rows and the native16 state."""

from __future__ import annotations

from rehearsal.world_models.cosmos.adapter import CosmosAdapter, CosmosEmbodiment

COSMOS = CosmosEmbodiment(
    embodiment="robocasa",
    contract_embodiment="robocasa",
    # The rows the simulator executes: the Cosmos training actions.
    action_space="executed_osc12",
    action_dim=12,
    state_dim=16,
    views=list,
    adapter_class=lambda: CosmosAdapter,
)
