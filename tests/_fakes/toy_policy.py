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

"""A tiny policy backend with Gaussian chunk log-probabilities and an optional value head."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from rehearsal.core.policy import PolicyBackend, RowOutputs
from rehearsal.core.specs import PolicySpec

DIM, CHUNK, ACTION = 6, 2, 3


class Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(DIM, DIM)
        self.norm = nn.LayerNorm(DIM)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        out = self.linear(hidden.to(self.linear.weight.dtype)).float()
        return hidden + self.norm(out.to(self.norm.weight.dtype)).float()


class ToyPolicy(nn.Module):
    """Mean actions from two residual blocks; ``mixed`` makes the linears bf16."""

    def __init__(self, *, seed: int, mixed: bool, add_value_head: bool = True) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.blocks = nn.ModuleList([Block(), Block()])
        self.head = nn.Linear(DIM, CHUNK * ACTION)
        self.value_head = nn.Linear(DIM, 1) if add_value_head else None
        # Trainable but never used by forward, like OpenPI's action-expert
        # lm_head: no gradient, so the optimizer never holds state for it.
        self.unused_head = nn.Linear(DIM, 2)
        if mixed:
            for block in self.blocks:
                block.linear.to(torch.bfloat16)

    def forward(self, forward_inputs: dict[str, torch.Tensor], compute_values=False):
        hidden = forward_inputs["x"].float()
        for block in self.blocks:
            hidden = block(hidden)
        mean = self.head(hidden).reshape(-1, CHUNK, ACTION)
        logprobs = -0.5 * (forward_inputs["target"].float() - mean).square()
        values = self.value_head(hidden)[:, 0] if self.value_head is not None else None
        return {"logprobs": logprobs, "values": values}

    def gradient_checkpointing_enable(self) -> None:
        pass


class ToyBackend(PolicyBackend):
    name = "toy"

    def build(self, model_cfg: Any) -> Any:
        return ToyPolicy(
            seed=int(model_cfg["seed"]),
            mixed=bool(model_cfg["mixed"]),
            add_value_head=model_cfg["add_value_head"],
        )

    def validate_offline_cfg(self, cfg: Any, embodiment: Any) -> None:
        raise NotImplementedError

    def spec(self, cfg: Any) -> PolicySpec:
        return PolicySpec(
            chunk_length=CHUNK,
            action_dim=ACTION,
            cameras=(),
            has_value_head=cfg.actor.model.add_value_head,
        )

    def shard_units(self, model: Any) -> list[nn.Module]:
        return list(model.blocks)

    def optimizer_group(self, parameter_name: str) -> str:
        return "critic" if "value_head" in parameter_name else "policy"

    def forward_rows(self, model, policy_inputs, *, with_values: bool) -> RowOutputs:
        outputs = model(forward_inputs=policy_inputs, compute_values=with_values)
        rows = outputs["logprobs"].shape[0]
        return RowOutputs(
            logprobs=outputs["logprobs"].float().reshape(rows, -1).sum(dim=-1),
            values=outputs["values"].float() if with_values else None,
        )


class AdapterBackend(ToyBackend):
    """A plugin with a linear critic and a separate rate for the action projection."""

    def validate_offline_cfg(self, cfg, embodiment):
        pass

    def spec(self, cfg):
        model = cfg.actor.model
        return PolicySpec(
            chunk_length=model.num_action_chunks,
            action_dim=model.action_dim,
            cameras=(),
            has_value_head=model.add_value_head,
        )

    def validate_critic(self, cfg):
        if cfg.actor.model.add_value_head and cfg.actor.model.critic.type != "linear":
            raise ValueError("The adapter policy requires a linear critic.")

    def optimizer_groups(self, model_cfg, optim, *, with_critic):
        groups = super().optimizer_groups(model_cfg, optim, with_critic=with_critic)
        groups["adapter"] = ("actor", model_cfg.adapter_lr)
        return groups

    def optimizer_group(self, parameter_name):
        if parameter_name.startswith("head."):
            return "adapter"
        return super().optimizer_group(parameter_name)
