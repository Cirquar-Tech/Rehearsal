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

"""The policy interface: what the rollout and the trainer call, and the
backend that builds a policy family."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar

import torch

from rehearsal.core.specs import PolicySpec


class BasePolicy(ABC):
    """A policy model (an ``nn.Module``) trained on imagined rollouts."""

    @abstractmethod
    def predict_action_batch(
        self,
        env_obs: dict[str, Any],
        mode: str = "train",
        compute_values: bool = True,
        *,
        sampling_seeds: list[int] | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Sample actions for a batch of observations; returns them with
        ``prev_logprobs``, ``prev_values`` and the ``forward_inputs`` the
        training forward re-evaluates. ``mode="eval"`` samples
        deterministically. Only policies used with ``rollout.use_sampling_seed``
        receive ``sampling_seeds``, one per observation in batch order."""

    def predict_value_batch(self, env_obs: dict[str, Any]) -> torch.Tensor:
        """Return one FP32 bootstrap value per observation, shape ``[B]``.

        Rollout requests this operation when ``algorithm.bootstrap`` is enabled.
        It must not sample actions or consume the actor's random numbers.
        """
        raise NotImplementedError("This policy does not implement bootstrap values.")

    @abstractmethod
    def forward(
        self, forward_inputs: dict[str, Any], compute_values: bool = False
    ) -> dict[str, Any]:
        """``logprobs`` (and ``values``) of stored ``forward_inputs`` under the
        current weights."""


@dataclass
class RowOutputs:
    """A training forward's outputs, one row per stored policy chunk.

    Attributes:
        logprobs: Chunk log-probabilities (the sum over the chunk's action
            elements), float32, ``[R]``.
        values: Critic values, float32 ``[R]``, or ``None`` without a critic.
        value_logits: A distributional critic's logits, ``[R, K]``.
        value_support: Its bin centers, ``[K]``.
        extra: Additional actor outputs for the policy loss, with gradients.
    """

    logprobs: torch.Tensor
    values: torch.Tensor | None = None
    value_logits: torch.Tensor | None = None
    value_support: torch.Tensor | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class PolicyBackend(ABC):
    """What the framework needs from a policy family besides the model.

    A backend is selected by ``actor.model.model_type`` and registered in
    :mod:`rehearsal.policies`. It owns its config section and trained-weight
    loading; the policy it builds owns its own input preprocessing (camera
    choice, resizing, state normalization).
    """

    #: The ``model_type`` this backend is registered as.
    name: ClassVar[str]

    def model_config(self, configs: Mapping[str, Any]) -> Any:
        """Build the backend's config from each robot's ``actor.model``, in name order.

        A single robot uses its own model config. A policy serving multiple
        robots gets the first config with all robots under ``embodiments``.
        """
        if len(configs) == 1:
            return next(iter(configs.values()))
        return self._named_model_config(configs)

    @staticmethod
    def _named_model_config(configs: Mapping[str, Any]) -> Any:
        """Resolve each robot's settings in its own recipe before combining them."""
        from omegaconf import OmegaConf

        models = {
            name: OmegaConf.to_container(model, resolve=True)
            for name, model in configs.items()
        }
        return OmegaConf.create({**next(iter(models.values())), "embodiments": models})

    @abstractmethod
    def build(self, model_cfg: Any) -> BasePolicy:
        """Build the policy from the backend's combined model config."""

    def build_for_evaluation(self, model_cfg: Any) -> BasePolicy:
        """Build just the model needed to generate actions in a simulator."""
        return self.build(model_cfg)

    @abstractmethod
    def validate_offline_cfg(self, cfg: Any, embodiment: Any) -> None:
        """Check ``actor.model`` against the recipe and embodiment."""

    def validate_critic(self, cfg: Any) -> None:
        """Check backend-specific critic settings for training and offline rollout."""

    @abstractmethod
    def spec(self, cfg: Any) -> PolicySpec:
        """What the policy reads and predicts under a validated recipe."""

    def validate_embodiments(self, cfgs: Mapping[str, Any]) -> None:
        """Check that one policy serves every embodiment of a run over several
        (``embodiments``), from their validated configs, by name. The model
        is built from :func:`rehearsal.embodiment_config.policy_model_cfg`.

        By default a backend serves one embodiment per run.
        """
        raise ValueError(
            f"The {self.name} policy serves one embodiment per run; a run over "
            "several embodiments needs a policy that serves them all (openpi)."
        )

    def validate_replay_input(
        self, inputs: Mapping[str, Any], embodiment_index: int
    ) -> None:
        """Check one saved chunk against its branch's sorted embodiment index.

        A single robot has index zero. Only backends that encode a private
        route in stored inputs need to implement this check.
        """

    @abstractmethod
    def shard_units(self, model: BasePolicy) -> list[torch.nn.Module]:
        """Submodules the training engine shards as units (transformer blocks,
        a critic backbone); every one holds parameters."""

    def optimizer_groups(
        self, model_cfg: Any, optim: Any, *, with_critic: bool
    ) -> dict[str, tuple[str, float]]:
        """Map group names to (optimizer role, learning rate) before model construction."""
        groups = {"policy": ("actor", float(optim.lr))}
        if with_critic:
            groups["critic"] = ("critic", float(optim.value_lr))
        return groups

    @abstractmethod
    def optimizer_group(self, parameter_name: str) -> str:
        """Name of the trainable parameter's group in ``OptimConfig.groups``."""

    @abstractmethod
    def forward_rows(
        self, model: BasePolicy, policy_inputs: dict[str, Any], *, with_values: bool
    ) -> RowOutputs:
        """Re-evaluate stored rollout chunks under the current weights."""

    def load_trained_weights(self, model: BasePolicy, checkpoint: Any) -> None:
        """Load a training checkpoint's policy weights into ``model``.

        ``checkpoint`` is a runner checkpoint (``global_step_N``). The recipe's
        initial policy supplies the normalization and transforms of ``model``.
        """
        raise NotImplementedError(f"Policy {self.name!r} cannot load trained weights.")
