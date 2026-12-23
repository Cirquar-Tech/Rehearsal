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

"""Training rows and every rank's share of an update.

The only place samples become tensors. A row is one valid chunk of one
branch; a branch that ended early contributes fewer rows and nothing is
padded. The driver plans an update from the rows' scalars alone
(:func:`rank_plans`); the policy inputs stay where the rollout made them
until each rank fetches its own rows, and :meth:`RankPlan.micro_batches`
stacks them on the rank.

The driver schedules each branch on one rank for all epochs. Each step
has a common micro-batch count across ranks so FSDP executes the same
collectives. This module maps the scheduled branches to local rows.

Each row carries a weight normalized over its whole step (across ranks and
micro-batches), so ``sum(weight * term)`` over every micro-batch of every
rank is the step's loss:

- ``chunk_mean``: every valid chunk weighs ``1 / chunks_in_step``.
- ``branch_mean``: a branch with ``L`` chunks gives each ``1 / (L * branches)``
  to give each branch the same weight.

Each row carries a robot index for per-embodiment metrics. Rows of every
embodiment share steps and micro-batches because the policy stores their
inputs in one layout.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import torch

from rehearsal.rollout.sample import Sample
from rehearsal.training.advantages import Advantages
from rehearsal.training.dp_schedule import build_dp_schedule
from rehearsal.training.objective import MicroBatch

#: Where a row's policy inputs are found: its branch's uid and its chunk.
RowKey = tuple[str, int]
Reduction = Literal["chunk_mean", "branch_mean"]


def stack_inputs(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Stack per-row policy inputs key by key, recursing into mappings."""
    keys = items[0].keys()
    stacked: dict[str, Any] = {}
    for key in keys:
        values = [item[key] for item in items]
        if isinstance(values[0], Mapping):
            stacked[key] = stack_inputs(values)
        elif isinstance(values[0], torch.Tensor):
            stacked[key] = torch.stack(values)
        else:
            raise TypeError(f"Policy input {key!r} is neither a tensor nor a mapping.")
    return stacked


@dataclass
class TrainRows:
    """Every valid chunk of an update, one row each.

    Attributes:
        sample: Index of the row's branch in ``uids``.
        chunk: The row's chunk index within its branch.
        old_logprobs: Chunk log-probabilities under the rollout policy.
        old_values: The rollout critic's values, or ``None``.
        advantages: Per-row advantages.
        returns: Per-row value targets, or ``None`` without a critic.
        uids: The uid of each branch the rows come from.
        value_valid: Per row, whether its value learns its return, or
            ``None`` without a critic.
        embodiments: The run's embodiments in sorted order.
        embodiment: Each row's index into ``embodiments``.
        extra: Optional tensors from the advantage function, indexed by row.
    """

    sample: torch.Tensor
    chunk: torch.Tensor
    old_logprobs: torch.Tensor
    old_values: torch.Tensor | None
    advantages: torch.Tensor
    returns: torch.Tensor | None
    uids: list[str]
    embodiments: tuple[str, ...]
    embodiment: torch.Tensor
    value_valid: torch.Tensor | None = None
    extra: dict[str, torch.Tensor] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.sample.numel())

    @property
    def branches(self) -> int:
        return len(self.uids)

    def keys(self, rows: Sequence[int]) -> list[RowKey]:
        """Where the selected rows' policy inputs are found."""
        return [(self.uids[int(self.sample[r])], int(self.chunk[r])) for r in rows]


def collate(advantages: Advantages, embodiments: Sequence[str]) -> TrainRows:
    """Collate kept chunks in branch-major order, indexed by the run's robot names."""
    samples = advantages.samples
    sample_index, chunk_index, logprobs, values = [], [], [], []
    with_values = advantages.returns is not None
    for index, sample in enumerate(samples):
        for chunk, step in enumerate(sample.steps):
            sample_index.append(index)
            chunk_index.append(chunk)
            logprobs.append(step.logprob)
            if with_values:
                values.append(step.value)
    sample_tensor = torch.tensor(sample_index)
    chunk_tensor = torch.tensor(chunk_index)
    return TrainRows(
        sample=sample_tensor,
        chunk=chunk_tensor,
        old_logprobs=torch.stack(logprobs).float(),
        old_values=torch.stack(values).float() if with_values else None,
        advantages=advantages.advantages[sample_tensor, chunk_tensor],
        returns=(
            advantages.returns[sample_tensor, chunk_tensor] if with_values else None
        ),
        extra={
            key: value[sample_tensor, chunk_tensor]
            for key, value in advantages.extra.items()
        },
        uids=[sample.uid for sample in samples],
        value_valid=(
            advantages.value_valid[sample_tensor, chunk_tensor] if with_values else None
        ),
        embodiments=tuple(embodiments),
        embodiment=torch.tensor(
            [embodiments.index(sample.embodiment) for sample in samples]
        )[sample_tensor],
    )


def sample_inputs(
    samples: Sequence[Sample], keys: Sequence[RowKey]
) -> list[Mapping[str, Any]]:
    """The policy inputs of rows ``keys`` from samples held in this process."""
    by_uid = {sample.uid: sample for sample in samples}
    return [by_uid[uid].steps[chunk].policy_inputs for uid, chunk in keys]


def row_weights(
    rows: TrainRows, step_row_indices: torch.Tensor, reduction: Reduction
) -> torch.Tensor:
    """Step-normalized weights of the step's rows (they sum to one)."""
    if reduction == "chunk_mean":
        count = step_row_indices.numel()
        return torch.full((count,), 1.0 / count)
    if reduction == "branch_mean":
        # Only supervised rows count toward each branch's share of this loss.
        branches, index, counts = rows.sample[step_row_indices].unique(
            return_inverse=True, return_counts=True
        )
        return (1.0 / (counts[index].double() * branches.numel())).float()
    raise ValueError(f"Unknown loss reduction {reduction!r}.")


@dataclass
class MicroPlan:
    """One micro-batch of a rank: its local rows and their step weights
    (``value_weights``: of the value loss, with a critic)."""

    rows: torch.Tensor
    weights: torch.Tensor
    value_weights: torch.Tensor | None = None


@dataclass
class RankPlan:
    """One rank's share of an update.

    Attributes:
        keys: Each local row's policy-input location, in local order; the rank
            fetches the inputs in this order.
        old_logprobs: Per local row.
        advantages: Per local row.
        old_values: Per local row, or ``None`` without a critic.
        returns: Per local row, or ``None`` without a critic.
        steps: ``[step][micro]`` over every update epoch, in order.
        embodiments: The run's embodiments in sorted order.
        embodiment: Each local row's index into ``embodiments``.
        extra: This rank's rows of the advantage function's optional tensors.
    """

    keys: list[RowKey]
    old_logprobs: torch.Tensor
    advantages: torch.Tensor
    old_values: torch.Tensor | None
    returns: torch.Tensor | None
    steps: list[list[MicroPlan]]
    embodiments: tuple[str, ...]
    embodiment: torch.Tensor
    extra: dict[str, torch.Tensor] = field(default_factory=dict)

    def micro_batches(
        self, inputs: Sequence[Mapping[str, Any]]
    ) -> list[list[MicroBatch]]:
        """The steps' micro-batches; ``inputs`` are the local rows' policy
        inputs, in ``keys`` order."""

        def batch(micro: MicroPlan) -> MicroBatch:
            rows = micro.rows
            return MicroBatch(
                policy_inputs=stack_inputs([inputs[i] for i in rows.tolist()]),
                old_logprobs=self.old_logprobs[rows],
                advantages=self.advantages[rows],
                extra={key: value[rows] for key, value in self.extra.items()},
                weights=micro.weights,
                value_weights=micro.value_weights,
                returns=None if self.returns is None else self.returns[rows],
                old_values=None if self.old_values is None else self.old_values[rows],
                embodiments=self.embodiments,
                embodiment=self.embodiment[rows],
            )

        return [[batch(micro) for micro in step] for step in self.steps]


def rank_plans(
    rows: TrainRows,
    *,
    branches_per_step: int | None = None,
    rows_per_step: int | None = None,
    update_epochs: int,
    world_size: int,
    micro_batch_rows: int,
    reduction: Reduction,
    seed: int,
    home: torch.Tensor | None = None,
    trainer_nodes: Sequence[tuple[str, str]] | None = None,
) -> list[RankPlan]:
    """Every rank's share of one update, planned from the rows' scalars.

    Size steps by branch count or target rows. The schedule balances step
    loads once, then shuffles equal-length branches within each rank per epoch.

    Args:
        rows: The update's rows.
        branches_per_step: Target branches per step, if set.
        rows_per_step: Target rows per step when sizing by rows.
        update_epochs: Passes over the update's rows.
        world_size: The trainer ranks.
        micro_batch_rows: At most this many rows per micro-batch.
        reduction: How a step's loss averages its rows.
        seed: The update's seed.
        home: Each branch's home rank or ``None``.
        trainer_nodes: Each trainer's node for local balancing.
    """
    owner, schedule = build_dp_schedule(
        torch.bincount(rows.sample, minlength=rows.branches),
        branches_per_step=branches_per_step,
        rows_per_step=rows_per_step,
        update_epochs=update_epochs,
        world_size=world_size,
        micro_batch_rows=micro_batch_rows,
        seed=seed,
        home=home,
        trainer_nodes=trainer_nodes,
    )
    branch_rows: dict[int, list[int]] = {}
    for row, branch in enumerate(rows.sample.tolist()):
        branch_rows.setdefault(branch, []).append(row)
    row_owner = owner[rows.sample]
    local = [torch.where(row_owner == rank)[0] for rank in range(world_size)]
    position = torch.empty(len(rows), dtype=torch.long)
    for rank_rows in local:
        position[rank_rows] = torch.arange(rank_rows.numel())
    steps: list[list[list[MicroPlan]]] = [[] for _ in range(world_size)]
    for step in schedule:
        parts = [
            [row for branch in part for row in branch_rows[branch]]
            for part in step.parts
        ]
        micro_batches = step.micro_batches
        step_rows = torch.tensor([row for part in parts for row in part])
        weights = row_weights(rows, step_rows, reduction)
        values = None
        if rows.value_valid is not None:
            learns = rows.value_valid[step_rows]
            if learns.all():
                values = weights
            else:
                values = torch.zeros_like(weights)
                values[learns] = row_weights(rows, step_rows[learns], reduction)
        start = 0
        for rank, part in enumerate(parts):
            rank_weights = weights[start : start + len(part)]
            rank_values = None if values is None else values[start : start + len(part)]
            start += len(part)
            splits = zip(
                torch.tensor(part).tensor_split(micro_batches),
                rank_weights.tensor_split(micro_batches),
                (
                    [None] * micro_batches
                    if rank_values is None
                    else rank_values.tensor_split(micro_batches)
                ),
                strict=True,
            )
            steps[rank].append(
                [
                    # Clones: a view would carry the whole step's weights.
                    MicroPlan(
                        position[micro_rows],
                        micro_weights.clone(),
                        None if micro_values is None else micro_values.clone(),
                    )
                    for micro_rows, micro_weights, micro_values in splits
                ]
            )
    return [
        RankPlan(
            keys=rows.keys(rank_rows.tolist()),
            old_logprobs=rows.old_logprobs[rank_rows],
            advantages=rows.advantages[rank_rows],
            extra={key: value[rank_rows] for key, value in rows.extra.items()},
            old_values=None if rows.old_values is None else rows.old_values[rank_rows],
            returns=None if rows.returns is None else rows.returns[rank_rows],
            steps=steps[rank],
            embodiments=rows.embodiments,
            embodiment=rows.embodiment[rank_rows],
        )
        for rank, rank_rows in enumerate(local)
    ]
