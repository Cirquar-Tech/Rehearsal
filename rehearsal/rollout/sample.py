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

"""What one imagined branch produced: the unit rollout hands to training.

A :class:`Sample` is one branch rolled out from one offline context: up to
``max_chunks`` policy chunks, each a :class:`ChunkStep`. Branches that end
early simply have fewer steps; nothing is padded here. Several branches from
the same context form a group (``group``/``member``; a group may have one branch).
Rollout code knows no algorithm: advantages, returns and loss weights are
computed on the training side from these fields.
"""

from __future__ import annotations

import enum
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import torch


class SampleEnd(enum.Enum):
    """Why a branch's last step is its last."""

    #: A true MDP terminal (for example the reward model judged success);
    #: nothing follows, so no value is bootstrapped.
    TERMINATED = "terminated"
    #: The episode was cut short (a time limit or the recorded horizon).
    TRUNCATED = "truncated"
    #: The rollout reached its chunk budget while the episode continues.
    CUT = "cut"


@dataclass
class ChunkStep:
    """One policy chunk of a branch and what followed it.

    Attributes:
        policy_inputs: Inputs the policy's training forward needs for this
            chunk, as its backend packed them at rollout time; ``None`` in
            the samples a rollout worker returns, which keeps the inputs
            until a trainer rank fetches them.
        actions: The policy's action chunk, ``[P, A]``.
        logprob: Log-probability of the whole chunk under the rollout policy
            (the sum over its action elements), a float32 scalar.
        value: The critic's value of the chunk's observation, or ``None``
            without a critic.
        reward: The chunk's reward: the sum of its per-action rewards.
        terminated: The chunk ended the episode at a true terminal.
        truncated: The chunk ended the episode by truncation.
        policy_version: Weight version of the policy that acted.
        reward_valid: The reward model gave the chunk a valid verdict; with an
            invalid one (an answer outside its protocol) ``reward`` is zero
            and training ignores the branch.
    """

    policy_inputs: Mapping[str, Any] | None
    actions: torch.Tensor
    logprob: torch.Tensor
    value: torch.Tensor | None
    reward: float
    terminated: bool
    truncated: bool
    policy_version: int
    reward_valid: bool = True

    @property
    def ended(self) -> bool:
        return self.terminated or self.truncated


@dataclass
class Sample:
    """One imagined branch.

    Attributes:
        uid: Unique within an update, stable across reruns of the same plan.
        group: Identity shared by the branches of one context sample.
        member: This branch's index in its group, ``0..group_size-1``.
        task_id: Stable integer id of the ``(embodiment, task)`` pair.
        steps: The branch's chunks, in order; only the last may end it.
        bootstrap_value: The critic's value after the last step, collected
            when ``algorithm.bootstrap`` is enabled and the branch did not
            terminate. The advantage function decides when to use it.
        metadata: Anchor identity, seeds and other facts for logging.
        embodiment: The branch's robot name.
    """

    uid: str
    group: tuple[int, ...]
    member: int
    task_id: int
    steps: list[ChunkStep]
    embodiment: str
    bootstrap_value: torch.Tensor | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def length(self) -> int:
        return len(self.steps)

    @property
    def end(self) -> SampleEnd:
        last = self.steps[-1]
        if last.terminated:
            return SampleEnd.TERMINATED
        if last.truncated:
            return SampleEnd.TRUNCATED
        return SampleEnd.CUT

    @property
    def score(self) -> float:
        """Undiscounted sum of the branch's chunk rewards."""
        return float(sum(step.reward for step in self.steps))

    @property
    def reward_valid(self) -> bool:
        """Every chunk's reward-model verdict was valid; training ignores a
        branch for which one was not."""
        return all(step.reward_valid for step in self.steps)
