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

"""Out-of-tree robots and their world-model entries for plugin tests."""

from dataclasses import replace

from rehearsal.embodiments.aloha_realworld.cosmos_contract import (
    COSMOS,
    AlohaCosmosAdapter,
)
from rehearsal.embodiments.aloha_realworld.embodiment import AlohaRealWorldEmbodiment
from rehearsal.embodiments.aloha_realworld.gigaworld_contract import (
    GIGAWORLD,
    AlohaGigaWorldAdapter,
)
from rehearsal.embodiments.aloha_realworld.saros_contract import SAROS as ALOHA
from rehearsal.embodiments.bajie.embodiment import BAJIEEmbodiment
from rehearsal.embodiments.bajie.saros_contract import SAROS as BAJIE


class ArmA(AlohaRealWorldEmbodiment):
    name = "arm_a"


class ArmB(BAJIEEmbodiment):
    name = "arm_b"


class OffsetArm(AlohaRealWorldEmbodiment):
    """An explicitly selected implementation of the same named robot."""

    def policy_states(self, cfg, observation):
        return observation["states"] + 1


class _CountChunks:
    """Count chunks that actually passed through the external adapter."""

    chunks = 0

    def adapt_actions(self, contexts, actions):
        self.chunks += 1
        return super().adapt_actions(contexts, actions)


class ArmACosmosAdapter(_CountChunks, AlohaCosmosAdapter):
    pass


class ArmAGigaWorldAdapter(_CountChunks, AlohaGigaWorldAdapter):
    pass


arm_a = replace(ALOHA, embodiment=ArmA.name)
arm_b = replace(BAJIE, embodiment=ArmB.name)
cosmos_arm_a = replace(
    COSMOS, embodiment=ArmA.name, adapter_class=lambda: ArmACosmosAdapter
)
gigaworld_arm_a = replace(
    GIGAWORLD, embodiment=ArmA.name, adapter_class=lambda: ArmAGigaWorldAdapter
)
