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
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import torch

#: Per-branch entry of ``WorldRewardOutput.aux``, declared by
#: :attr:`RewardSpec.full_marks`. True for a full-marks verdict, False for
#: other verdicts and None for an open window or an invalid answer.
#: Samplers read it from the chunk's ``reward_info``.
FULL_MARKS = "full_marks"

#: Branch-local state kept by a scorer across chunks. This data stays with
#: the policy and is excluded from world-model RPCs.
REWARD_STATE = "reward_state"


@dataclass
class RewardModelRequest:
    observations: dict[str, Any]
    next_observations: list[dict[str, Any]]
    actions: torch.Tensor
    #: Shared by the entire batch. Metadata belongs to the plugin.
    embodiment: str
    metadata: dict[str, Any] = field(default_factory=dict)
    task_descriptions: list[str] = field(default_factory=list)


@dataclass
class WorldRewardOutput:
    """A reward model's verdict on a batch of branches.

    Attributes:
        rewards: Per-action rewards ``[B, W]``.
        terminations: Per-action terminations ``[B, W]`` it judged, if any.
        metrics: Batch-level metrics, logged as ``rollout/reward/<key>``
            (``*_count`` keys summed over the step, the rest averaged over
            the scored chunks).
        aux: Per-branch and batch-level outputs for logging.
        valid: ``[B]`` bool: whether each branch got a valid verdict. A branch
            whose answer did not follow the reward model's protocol gets no
            reward from it, and training ignores the branch. ``None``: every
            verdict is valid.
        pending: ``[B]`` bool: the branch's verdict waits for later chunks
            (for example a reward window not yet complete). A branch that
            ends on such a chunk never gets its verdict, and training ignores
            it as an invalid one. ``None``: no verdict is pending.
    """

    rewards: torch.Tensor
    terminations: torch.Tensor | None = None
    metrics: dict[str, torch.Tensor | float] = field(default_factory=dict)
    aux: dict[str, Any] = field(default_factory=dict)
    valid: torch.Tensor | None = None
    pending: torch.Tensor | None = None


class BaseRewardModel(torch.nn.Module, ABC):
    """Frozen reward model that scores imagined transitions; none is trained here.

    The rollout worker calls :meth:`offload` and :meth:`reload` around the
    phases that do not score, and :meth:`close` once at the end.
    """

    def request_metadata(
        self,
        *,
        current_obs: dict[str, Any],
        actions: Any,
        output: Any,
        contexts: list[Any],
        scoring_indices: list[int],
    ) -> dict[str, Any]:
        """Return protocol-specific request metadata for one imagined chunk.

        ``actions`` are the policy's ``[B, P, A]`` actions, ``output`` is the
        world model's chunk output and ``contexts`` the full batch of branch
        contexts. Return one entry per scored branch in each list, tuple or
        tensor, in ``scoring_indices`` order. Scoring may rebatch compatible
        rows. Store state that spans chunks in ``output.next_contexts`` metadata.
        """
        del current_obs, actions, output, contexts, scoring_indices
        return {}

    @abstractmethod
    def score(self, request: RewardModelRequest) -> WorldRewardOutput:
        """Score imagined transitions during world-model rollout."""

    def consume_timing(self) -> dict[str, float]:
        """Return and reset the seconds spent in scoring stages since the last call."""
        return {}

    def offload(self) -> dict[str, float]:
        """Free the GPU outside scoring; its metrics. By default the model stays
        resident."""
        return {}

    def reload(self) -> dict[str, float]:
        """Undo :meth:`offload` before scoring; its metrics."""
        return {}

    def close(self) -> None:
        """Release the scorer's own resources. Service hosts close shared engines."""


@dataclass(frozen=True)
class SRTSpec:
    """Request requirements of one protocol served by SGLang SRT.

    A text-only protocol sends zero images. Model, capacity, server URLs and
    engine options come from the recipe's validated reward_model section.
    """

    images_per_prompt: int
    processor_kwargs: dict[str, Any] = field(default_factory=dict)
    fp32_lm_head: bool = False


@dataclass(frozen=True)
class RewardSpec:
    """Scoring capabilities and optional serving requirements.

    Only "maximum" guarantees that a FULL_MARKS verdict gives the highest
    possible reward. "reported" may provide the verdict without this guarantee.
    """

    needs_native_states: bool = False
    full_marks: Literal["absent", "reported", "maximum"] = "absent"
    srt: SRTSpec | None = None
    #: Generated camera views the scorer consumes, independent of serving.
    cameras: tuple[str, ...] = ()


class RewardBackend(Protocol):
    """Recipe-selected scoring plugin. Each method receives a single
    embodiment's full configuration. Only build creates a live scorer.
    """

    def normalize(self, cfg: Any) -> None:
        """Validate and normalize cfg.reward_model before launching workers."""
        ...

    def spec(self, cfg: Any) -> RewardSpec:
        """Describe the validated reward without loading a model or processor."""
        ...

    def build(self, cfg: Any, *, urls: tuple[str, ...]) -> BaseRewardModel:
        """Build a scorer. Local rewards receive an empty tuple of URLs."""
        ...
