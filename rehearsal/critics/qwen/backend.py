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

"""Qwen critic configuration and construction for PPO."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import torch

from rehearsal.core.critic import CriticBackend
from rehearsal.critics.qwen.config import CriticConfig, get_critic_config

if TYPE_CHECKING:
    from rehearsal.critics.qwen.model import QwenDistributionalCritic


class QwenCriticBackend(CriticBackend):
    checkpoint_prefix = "qwen_critic."

    def validate_config(self, cfg: Any) -> None:
        from rehearsal.embodiments import embodiment_for_cfg

        config = CriticConfig.from_mapping(cfg.actor.model.critic)
        if config.subtask and not cfg.offline_data.windows_path:
            raise ValueError(
                "critic.subtask needs rollouts from reward windows "
                "(offline_data.windows_path), whose anchors name a subtask."
            )
        embodiment = embodiment_for_cfg(cfg)
        missing = sorted(set(config.views) - set(embodiment.cameras))
        if missing:
            raise ValueError(
                f"critic.views {missing} are not {embodiment.name} cameras."
            )

    def shared_config(self, config: Mapping[str, Any]) -> dict[str, Any]:
        # Views and state are padded per robot. All rows share the same image size.
        return {k: v for k, v in config.items() if k not in {"views", "state_dim"}}

    def backbone_lr(self, config: Any, value_lr: float) -> float:
        return float(config.get("backbone_lr", CriticConfig.backbone_lr))

    def build(self, model_cfg: Any, dtype: torch.dtype) -> QwenDistributionalCritic:
        from rehearsal.critics.qwen.model import QwenDistributionalCritic

        critic = QwenDistributionalCritic.from_local_checkpoint(
            get_critic_config(model_cfg), dtype=dtype
        )
        if "embodiments" in model_cfg:
            critic.set_embodiments(
                {
                    name: CriticConfig.from_mapping(sub.critic)
                    for name, sub in model_cfg.embodiments.items()
                }
            )
        return critic
