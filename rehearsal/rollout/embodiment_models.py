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

"""Dispatch a batch to its robot's world model and reward model.

Each embodiment has its own world-model adapter and reward protocol, while
one engine and one set of reward servers serve them all. A rollout worker
holds one model per embodiment behind a single model of each kind, which
routes a batch to its embodiment's model. A service batch holds one
embodiment's branches (its batch key includes the embodiment, which each
branch's context names: :data:`~rehearsal.core.world_model_io.EMBODIMENT`).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import torch

from rehearsal.core.reward import BaseRewardModel, RewardModelRequest
from rehearsal.core.world_model import BaseWorldModel, WorldModelRolloutRequest
from rehearsal.core.world_model_io import EMBODIMENT, WorldModelEnvOutput


def _summed(metrics: Iterable[Mapping[str, float]]) -> dict[str, float]:
    total: dict[str, float] = defaultdict(float)
    for item in metrics:
        for key, value in item.items():
            total[key] += float(value)
    return dict(total)


class EmbodimentWorldModels(BaseWorldModel):
    """A world model per embodiment, stepped as one.

    It converts policy actions into the declared action space of the current
    batch's embodiment. Residency acts on
    every member; members that share an engine wake and sleep it once.

    Args:
        models: Each embodiment's world model, by name.
        converts: Each embodiment's map from policy actions into its model's
            action space (``Embodiment.action_converter``), or ``None``.
    """

    def __init__(
        self,
        models: Mapping[str, BaseWorldModel],
        converts: Mapping[str, Callable[[Any], torch.Tensor] | None],
    ) -> None:
        super().__init__()
        self.members = torch.nn.ModuleDict(dict(models))
        self.converts = dict(converts)

    def rollout(self, request: WorldModelRolloutRequest) -> WorldModelEnvOutput:
        name = request.contexts[0].metadata[EMBODIMENT]
        return self.members[name].rollout(
            WorldModelRolloutRequest.from_policy_actions(
                request.contexts,
                request.policy_actions,
                self.converts[name],
                request.metadata,
            )
        )

    def close(self) -> None:
        """Close each adapter. The WM worker owns any shared engine."""
        for model in self.members.values():
            model.close()

    def offload(self) -> dict[str, float]:
        return _summed(model.offload() for model in self.members.values())

    def reload(self) -> dict[str, float]:
        return _summed(model.reload() for model in self.members.values())


class EmbodimentRewardModels(BaseRewardModel):
    """A reward model per embodiment (its protocol), scoring as one.

    The members may share inference endpoints managed by a service host.
    The service routes requests by the batch's embodiment, keeping the
    members' request metadata private to their scoring protocols.

    Args:
        models: Each embodiment's reward model, by name, all of one type.
    """

    def __init__(self, models: Mapping[str, BaseRewardModel]) -> None:
        super().__init__()
        self.members = torch.nn.ModuleDict(dict(models))

    def request_metadata(
        self,
        *,
        current_obs: dict[str, Any],
        actions: Any,
        output: Any,
        contexts: list[Any],
        scoring_indices: list[int],
    ) -> dict[str, Any]:
        name = contexts[0].metadata[EMBODIMENT]
        return self.members[name].request_metadata(
            current_obs=current_obs,
            actions=actions,
            output=output,
            contexts=contexts,
            scoring_indices=scoring_indices,
        )

    def score(self, request: RewardModelRequest) -> Any:
        return self.members[request.embodiment].score(request)

    def consume_timing(self) -> dict[str, float]:
        return _summed(model.consume_timing() for model in self.members.values())

    def offload(self) -> dict[str, float]:
        return _summed(model.offload() for model in self.members.values())

    def reload(self) -> dict[str, float]:
        return _summed(model.reload() for model in self.members.values())

    def close(self) -> None:
        for model in self.members.values():
            model.close()
