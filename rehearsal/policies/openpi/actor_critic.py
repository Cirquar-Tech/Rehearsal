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

"""Compose an OpenPI actor and an independent value model."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from rehearsal.core.critic import BaseCritic
from rehearsal.core.policy import BasePolicy
from rehearsal.policies.openpi.checkpoint import CRITIC_PREFIXES, checkpoint_name

if TYPE_CHECKING:
    from rehearsal.policies.openpi.policy import Pi05Policy


def _pack_inputs(actor, critic):
    """Keep the original flat replay layout, with keys local to each model."""
    return {**actor, **{f"critic_{key}": value for key, value in critic.items()}}


def _split_inputs(inputs):
    actor, critic = {}, {}
    for key, value in inputs.items():
        if key.startswith("critic_"):
            critic[key.removeprefix("critic_")] = value
        else:
            actor[key] = value
    return actor, critic


class ActorCritic(nn.Module, BasePolicy):
    """Two independent models with one weight version and one FSDP root."""

    def __init__(
        self,
        actor: Pi05Policy,
        critic: BaseCritic,
        *,
        checkpoint_prefix: str = "critic.",
    ):
        super().__init__()
        if checkpoint_prefix not in CRITIC_PREFIXES:
            raise ValueError(
                f"Unsupported critic checkpoint prefix {checkpoint_prefix!r}."
            )
        self.actor = actor
        self.critic = critic
        self.checkpoint_prefix = checkpoint_prefix

    def checkpoint_name(self, name: str) -> str:
        return checkpoint_name(name, critic_prefix=self.checkpoint_prefix)

    @torch.no_grad()
    def predict_action_batch(
        self,
        env_obs,
        mode="train",
        compute_values=True,
        *,
        sampling_seeds: list[int] | None = None,
    ):
        prepared = self.actor.prepare_observation(env_obs)
        actions, result = self.actor.sample_actions(
            prepared, mode, sampling_seeds=sampling_seeds
        )
        if compute_values:
            state = (
                prepared.batch["state"] if self.critic.needs_normalized_state else None
            )
            inputs, output = self.critic.predict(env_obs, state)
            result["prev_values"] = output["values"]
            result["forward_inputs"] = _pack_inputs(result["forward_inputs"], inputs)
        return actions, result

    @torch.no_grad()
    def predict_value_batch(self, env_obs: dict[str, Any]) -> torch.Tensor:
        """Bootstrap without action sampling or an extra row in the replay."""
        state = None
        if self.critic.needs_normalized_state:
            state = self.actor.prepare_observation(env_obs).batch["state"]
        _, output = self.critic.predict(env_obs, state, store_inputs=False)
        return output["values"].float().reshape(-1)

    def forward(self, forward_inputs, compute_values=False):
        actions, observations = _split_inputs(forward_inputs)
        result = self.actor(forward_inputs=actions)
        if compute_values:
            # Only values cross roles. A plugin may also name a field logprobs.
            critic = dict(self.critic(observations))
            result["values"] = critic.pop("values")
            result["critic"] = critic
        return result

    def gradient_checkpointing_enable(self):
        self.actor.gradient_checkpointing_enable()
        self.critic.gradient_checkpointing_enable()

    def gradient_checkpointing_disable(self):
        self.actor.gradient_checkpointing_disable()
        self.critic.gradient_checkpointing_disable()
