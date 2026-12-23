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

"""The state-value model composed with a policy."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any, ClassVar

import torch
from torch import nn


class BaseCritic(nn.Module, ABC):
    """The same forward scores observations at rollout and during replay.

    Prepare batch-major CPU tensors (or trees of them) in row order, with
    stackable shapes across embodiments. Replay may already be on device.
    The policy supplies normalized state only when requested.
    """

    needs_normalized_state: bool = False

    @abstractmethod
    def prepare_inputs(
        self, observations: dict[str, Any], normalized_state: torch.Tensor | None
    ) -> dict[str, Any]:
        """Prepare local input keys. The policy owns the replay namespace."""

    @abstractmethod
    def forward(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """The value loss reads per-row ``values``. Other entries belong to the critic."""

    @torch.no_grad()
    def predict(self, observations, normalized_state, *, store_inputs=True):
        """Evaluate the current weights, retaining inputs only for action rows."""
        inputs = self.prepare_inputs(observations, normalized_state)
        return (inputs if store_inputs else None), self(inputs)

    def shard_units(self) -> list[nn.Module]:
        """Extra FSDP units, innermost first. The root covers all other parameters."""
        return []

    def gradient_checkpointing_enable(self) -> None:
        """Enable activation recomputation for models that support it."""

    def gradient_checkpointing_disable(self) -> None:
        """Disable activation recomputation."""


class CriticBackend(ABC):
    """Stateless factory selected by actor.model.critic.type.

    Configuration checks run on the driver. Build receives the policy model
    config, including each embodiment's overrides in a mixed run. Only the
    built-in Qwen backend uses the historical checkpoint namespace.
    """

    checkpoint_prefix: ClassVar[str] = "critic."

    def validate_config(self, cfg: Any) -> None:
        """Check one embodiment's recipe without constructing the model."""

    def shared_config(self, config: Mapping[str, Any]) -> dict[str, Any]:
        """Critic settings that must agree across embodiments sharing one model."""
        return {
            k: config[k] for k in ("type", "init_seed", "backbone_lr") if k in config
        }

    @abstractmethod
    def build(self, model_cfg: Any, dtype: torch.dtype) -> BaseCritic:
        """Build an independent value model with the given master dtype."""

    def backbone_lr(self, config: Any, value_lr: float) -> float:
        """Parameters in backbone.* share the critic optimizer with the head."""
        return float(config.get("backbone_lr", value_lr))
