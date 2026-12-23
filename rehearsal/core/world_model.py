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

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

import torch

from rehearsal.core.specs import WorldModelSpec
from rehearsal.core.world_model_io import (
    WorldModelContext,
    WorldModelEnvOutput,
    context_action_rows,
)

if TYPE_CHECKING:
    from rehearsal.serving.sglang.diffusion.launch import DiffusionClient
    from rehearsal.serving.sglang.launcher import LaunchSpec


@dataclass
class WorldModelRolloutRequest:
    """Action-conditioned request for stepping an imagined world-model rollout.

    ``actions`` are ``[B, P, *]`` rows in the model's ``action_space`` and
    ``history_actions`` each context's condition actions in that space
    (``[n, *]``). ``policy_actions`` are the policy's ``[B, P, A]`` rows,
    which next contexts store. Build one with :meth:`from_policy_actions`.
    """

    contexts: list[WorldModelContext]
    actions: torch.Tensor
    history_actions: list[torch.Tensor]
    policy_actions: torch.Tensor
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_policy_actions(
        cls,
        contexts: list[WorldModelContext],
        policy_actions: torch.Tensor,
        convert: Callable[[Any], torch.Tensor] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> WorldModelRolloutRequest:
        """Convert future and history actions with ``convert`` (see
        ``Embodiment.action_converter``); ``None`` keeps the policy's space."""
        convert = convert or (lambda actions: actions)
        width = int(policy_actions.shape[-1])
        return cls(
            contexts=contexts,
            actions=convert(policy_actions),
            history_actions=[
                convert(context_action_rows(context, width)) for context in contexts
            ],
            policy_actions=policy_actions,
            metadata=dict(metadata or {}),
        )


class BaseWorldModel(torch.nn.Module, ABC):
    """Action-conditioned rollout contract for REHEARSAL world models.

    The framework only steps world models; it never trains them.
    """

    @abstractmethod
    def rollout(self, request: WorldModelRolloutRequest) -> WorldModelEnvOutput:
        """Step imagined rollout state with action-conditioned dynamics."""

    def offload(self) -> dict[str, float]:
        """Free the GPU outside rollouts; its metrics. By default the model
        stays resident."""
        return {}

    def reload(self) -> dict[str, float]:
        """Undo :meth:`offload` for a rollout; its metrics."""
        return {}

    def close(self) -> None:
        """Release any services owned by this model at worker shutdown."""


class WorldModelBackend(ABC):
    """What the framework needs from a world-model backend besides the model.

    A backend is selected by ``world_model_env.model.model_type`` and
    registered in :mod:`rehearsal.world_models`. It owns its config section;
    the model it builds owns its own input preprocessing (camera choice,
    resizing, state and action encoding).
    Framework code calls these hooks instead of naming a backend.
    """

    #: The ``model_type`` this backend is registered as.
    name: ClassVar[str]
    #: Opt in only for a DiffusionSpec that can launch one replica per visible GPU.
    supports_data_parallelism: ClassVar[bool] = False

    def serving_spec(self, model_cfg: Any) -> LaunchSpec | None:
        """Opt into a worker-owned engine. Only then does build get engine=client."""
        return None

    def embodiments_serving_spec(
        self, model_cfgs: Mapping[str, Any]
    ) -> LaunchSpec | None:
        """Optional shared engine passed to build_embodiments as engine=client."""
        return None

    @abstractmethod
    def build(
        self,
        model_cfg: Any,
        torch_dtype: Any = None,
        *,
        engine: DiffusionClient | None = None,
    ) -> BaseWorldModel:
        """Build the model from a runtime config (see ``runtime_cfg``)."""

    def runtime_cfg(self, cfg: Any, model_cfg: Any) -> Any:
        """Customize the worker's private copy of the model configuration."""
        return model_cfg

    @abstractmethod
    def validate_offline_cfg(self, cfg: Any, embodiment: Any) -> None:
        """Check ``world_model_env.model`` against the recipe and embodiment."""

    @abstractmethod
    def spec(self, cfg: Any) -> WorldModelSpec:
        """What the model reads and generates under a validated recipe."""

    def validate_embodiments(self, cfgs: Mapping[str, Any]) -> None:
        """Check that one model serves every embodiment of a run over several
        (``embodiments``), from their validated configs, by name.

        By default a backend serves one embodiment per run.
        """
        raise ValueError(
            f"The {self.name} world model serves one embodiment per run; a run "
            "over several embodiments needs a world model that serves them all."
        )

    def build_embodiments(
        self,
        model_cfgs: Mapping[str, Any],
        torch_dtype: Any = None,
        *,
        engine: DiffusionClient | None = None,
    ) -> dict[str, BaseWorldModel]:
        """One model per embodiment of a run over several, from their runtime
        configs (``runtime_cfg``), by name; they may share one engine."""
        raise NotImplementedError(
            f"The {self.name} world model serves one embodiment per run."
        )
