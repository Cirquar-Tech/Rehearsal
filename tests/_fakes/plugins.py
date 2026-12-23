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

"""World models importable from outside Rehearsal's built-in registry."""

from _fakes.rollout import FakePolicy, FakeRewardModel, FakeWorldModel, P
from _fakes.toy_policy import ToyBackend

from rehearsal.core.reward import RewardSpec
from rehearsal.core.specs import WorldModelSpec
from rehearsal.core.world_model import WorldModelBackend


class CounterBackend(WorldModelBackend):
    name = "counter"

    def validate_offline_cfg(self, cfg, embodiment):
        pass

    def spec(self, cfg):
        return WorldModelSpec(
            condition_length=1,
            chunk_length=P,
            action_space="joint14",
            cameras=("head",),
        )

    def build(self, model_cfg, torch_dtype=None):
        return FakeWorldModel()


class PolicyBackend(ToyBackend):
    def build(self, model_cfg):
        return FakePolicy()


class LocalReward:
    def normalize(self, cfg):
        pass

    def spec(self, cfg):
        return RewardSpec()

    def build(self, cfg, *, urls):
        assert urls == ()
        return FakeRewardModel()
