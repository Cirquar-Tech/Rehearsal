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

"""Categorical return prediction with an FP32 scalar expectation for PPO."""

import torch
from torch import nn


class DistributionalValueHead(nn.Module):
    """Map features to fixed return bins, without a language generation head."""

    def __init__(
        self, input_dim: int, num_bins: int, value_min: float, value_max: float
    ):
        super().__init__()
        self.projection = nn.Linear(input_dim, num_bins, dtype=torch.float32)
        nn.init.normal_(self.projection.weight, std=0.01)
        nn.init.zeros_(self.projection.bias)
        self.register_buffer(
            "support",
            torch.linspace(value_min, value_max, num_bins, dtype=torch.float32),
        )

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return bin logits and their scalar expectation in FP32."""
        with torch.autocast(device_type=features.device.type, enabled=False):
            logits = self.projection(features.float())
            values = (logits.softmax(dim=-1) * self.support.float()).sum(
                dim=-1, keepdim=True
            )
        return {"values": values, "value_logits": logits, "value_support": self.support}
