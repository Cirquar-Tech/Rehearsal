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

"""A scalar PPO critic loaded by import path, without a model checkpoint."""

import torch
from torch import nn

from rehearsal.core.critic import BaseCritic, CriticBackend


class StateCritic(BaseCritic):
    """Regress returns on one feature of the normalized policy state."""

    needs_normalized_state = True

    def __init__(self, scale, dtype):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor([scale], dtype=dtype))

    def prepare_inputs(self, observations, normalized_state):
        return {"state": normalized_state.float().mean(-1).cpu()}

    def forward(self, inputs):
        return {"values": inputs["state"].to(self.scale) * self.scale}


class StateCriticBackend(CriticBackend):
    def validate_config(self, cfg):
        if cfg.actor.model.critic.get("scale", 1.0) <= 0:
            raise ValueError("critic.scale must be positive.")

    def build(self, model_cfg, dtype):
        return StateCritic(model_cfg.critic.get("scale", 1.0), dtype)
