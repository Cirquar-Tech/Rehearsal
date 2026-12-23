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

"""What a world model and a policy declare about their inputs and outputs.

Each backend reports its spec from the recipe (``WorldModelBackend.spec``,
``PolicyBackend.spec``); the offline validator checks the specs against each
other and against the embodiment, so it never reads a backend's config keys.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class WorldModelSpec:
    #: Recorded observations a branch conditions on before its first chunk.
    condition_length: int
    #: Observations generated, and policy actions consumed, per rollout step.
    chunk_length: int
    #: Embodiment action space the model is stepped in
    #: (``Embodiment.action_spaces``); the framework converts policy actions.
    action_space: str
    #: Embodiment cameras the model reads and generates.
    cameras: tuple[str, ...]
    #: Whether generated observations carry the embodiment's native states.
    predicts_states: bool = True


@dataclass(frozen=True)
class PolicySpec:
    #: Actions per predicted chunk.
    chunk_length: int
    #: Width of each action.
    action_dim: int
    #: Embodiment cameras the policy reads.
    cameras: tuple[str, ...]
    #: Whether the policy predicts values alongside actions.
    has_value_head: bool
    #: Whether the policy reads proprioceptive states.
    reads_states: bool = True


def check_specs(
    world_model: WorldModelSpec, policy: PolicySpec, embodiment: Any
) -> None:
    """Require the world model, the policy and the embodiment to fit together."""
    if policy.chunk_length != world_model.chunk_length:
        raise ValueError(
            f"The policy predicts {policy.chunk_length}-action chunks but the "
            f"world model steps {world_model.chunk_length} actions at a time."
        )
    if policy.action_dim != embodiment.policy_action_dim:
        raise ValueError(
            f"The policy predicts {policy.action_dim}-wide actions; "
            f"{embodiment.name} actions are {embodiment.policy_action_dim} wide."
        )
    if world_model.action_space not in embodiment.action_spaces:
        raise ValueError(
            f"The world model is stepped in {world_model.action_space!r} actions; "
            f"{embodiment.name} converts its policy actions to "
            f"{sorted(embodiment.action_spaces)}."
        )
    if policy.reads_states and not world_model.predicts_states:
        raise ValueError(
            "The policy reads proprioceptive states but the world model does "
            "not predict them."
        )
    for component, cameras in (
        ("world model", world_model.cameras),
        ("policy", policy.cameras),
    ):
        missing = sorted(set(cameras) - set(embodiment.cameras))
        if missing:
            raise ValueError(
                f"The {component} reads cameras {missing}; {embodiment.name} "
                f"has {list(embodiment.cameras)}."
            )
    unseen = sorted(set(policy.cameras) - set(world_model.cameras))
    if unseen:
        raise ValueError(
            f"The policy reads cameras {unseen} the world model does not generate "
            f"(it generates {list(world_model.cameras)})."
        )
