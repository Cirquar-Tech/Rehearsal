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

"""The reward model as a service: one branch's imagined chunk in, its reward out.

:class:`RewardService` answers in two stages. The reward model's
``request_metadata`` (CPU; a protocol may carry state into the branch's next
context) runs on batches of chunks as they are requested. The chunk's score
comes when the reward model is awake: while it is, requests are scored in
batches as they come; while it sleeps (another phase of ``rollout.phases``
holds the GPUs), they wait, and :meth:`RewardService.flush` scores them all
in the reward model's own phase. Only live branches are scored: a branch
that has ended asks for nothing.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import torch

from rehearsal.core.reward import BaseRewardModel, RewardModelRequest
from rehearsal.core.world_model_io import (
    EMBODIMENT,
    WorldModelContext,
    WorldModelEnvOutput,
    batch_signature,
    stack_nested,
)
from rehearsal.rollout.episode import reward_tensor
from rehearsal.services.executor import BatchedService
from rehearsal.services.world_model import WorldModelStep


@dataclass
class RewardItem:
    """One branch's chunk to score.

    Attributes:
        observation: The observation the chunk started from, with a leading
            batch axis of one.
        policy_actions: The policy's chunk, ``[P, A]``.
        step: What the world model imagined for the chunk. A reward protocol
            that keeps state across chunks writes it into
            ``step.next_context.metadata``.
        context: The branch's context the chunk started from.
    """

    observation: dict[str, Any]
    policy_actions: torch.Tensor
    step: WorldModelStep
    context: WorldModelContext


@dataclass
class RewardScore:
    """The reward model's verdict on one branch's chunk.

    Attributes:
        rewards: Per-action rewards ``[W]``, float32.
        terminations: Per-action terminations ``[W]`` the reward model judged,
            or ``None`` if it judges none.
        aux: The reward model's per-branch outputs: every ``aux`` entry that
            holds one item per branch (a tensor row or a list item). Entries
            describing the whole batch are not kept.
        valid: The reward model's answer was a valid verdict; training
            ignores a branch with an invalid one.
        pending: The verdict waits for later chunks of the branch
            (``WorldRewardOutput.pending``).
    """

    rewards: torch.Tensor
    terminations: torch.Tensor | None = None
    aux: dict[str, Any] = field(default_factory=dict)
    valid: bool = True
    pending: bool = False


def split_aux(aux: Mapping[str, Any], rows: int) -> list[dict[str, Any]]:
    """Per-branch reward outputs: the ``aux`` entries with one item per branch."""
    per_branch: list[dict[str, Any]] = [{} for _ in range(rows)]
    for key, value in aux.items():
        if isinstance(value, torch.Tensor):
            if value.ndim == 0 or int(value.shape[0]) != rows:
                continue
            value = value.detach().cpu()
            for index in range(rows):
                per_branch[index][key] = value[index].clone()
        elif isinstance(value, list | tuple) and len(value) == rows:
            for index in range(rows):
                per_branch[index][key] = value[index]
    return per_branch


def _item_key(item: RewardItem) -> Any:
    # The observation a chunk started from is the dataset's first frame for a
    # branch's first chunk and the world model's after; only equal shapes stack.
    # Chunks using different robot adapters always batch separately.
    return (
        item.context.metadata[EMBODIMENT],
        batch_signature(item.observation),
        tuple(batch_signature(frame) for frame in item.step.observations),
    )


class _Requests(BatchedService[RewardItem, "PendingReward"]):
    """The reward model's request metadata of batches of chunks; it may
    update the chunks' next contexts."""

    def __init__(self, model: BaseRewardModel, **options: Any) -> None:
        super().__init__(name="reward_request", **options)
        self.model = model

    async def submit(self, item: RewardItem) -> PendingReward:
        return await self._submit(item)

    def _batch_key(self, item: RewardItem) -> Any:
        return _item_key(item)

    def _run_batch_blocking(self, items: list[RewardItem]) -> list[PendingReward]:
        current_obs, output, actions, contexts = _batch(items)
        metadata = self.model.request_metadata(
            current_obs=current_obs,
            actions=actions,
            output=output,
            contexts=contexts,
            scoring_indices=list(range(len(items))),
        )
        rows = metadata_rows(dict(metadata), len(items))
        return [
            PendingReward(item=item, metadata=row)
            for item, row in zip(items, rows, strict=True)
        ]


class _Scores(BatchedService["PendingReward", RewardScore]):
    """The reward model's scores of batches of requested chunks."""

    def __init__(self, model: BaseRewardModel, **options: Any) -> None:
        super().__init__(name="reward", **options)
        self.model = model
        #: The model's batch metrics since the last report: ``*_count`` keys
        #: summed, the rest weighted by the batch's rows.
        self._model_sums: dict[str, float] = {}
        self._model_rows = 0

    def take_metrics(self) -> dict[str, float]:
        """Batching and timing, and the reward model's own metrics as
        ``rollout/reward/<key>``: counts summed, the rest averaged over the
        scored chunks."""
        metrics = super().take_metrics()
        with self._timing_lock:
            sums, rows = self._model_sums, self._model_rows
            self._model_sums, self._model_rows = {}, 0
        for key, value in sums.items():
            metrics[f"rollout/reward/{key}"] = (
                value if key.endswith("_count") else value / rows
            )
        return metrics

    def _add_model_metrics(self, metrics: Mapping[str, Any], rows: int) -> None:
        with self._timing_lock:
            self._model_rows += rows
            for key, value in metrics.items():
                value = float(value) if key.endswith("_count") else float(value) * rows
                self._model_sums[key] = self._model_sums.get(key, 0.0) + value

    async def submit(self, pending: PendingReward) -> RewardScore:
        return await self._submit(pending)

    def _batch_key(self, pending: PendingReward) -> Any:
        # A score batch can join rows from several request batches. Only rows
        # with the same fields and compatible tensors can be merged.
        return _item_key(pending.item), batch_signature(pending.metadata)

    def _run_batch_blocking(self, batch: list[PendingReward]) -> list[RewardScore]:
        items = [pending.item for pending in batch]
        rows = len(items)
        current_obs, output, actions, contexts = _batch(items)
        result = self.model.score(
            RewardModelRequest(
                observations=current_obs,
                next_observations=output.observations,
                actions=actions,
                embodiment=contexts[0].metadata[EMBODIMENT],
                task_descriptions=[
                    str(context.task_description) for context in contexts
                ],
                metadata=merge_metadata_rows([pending.metadata for pending in batch]),
            )
        )
        self._add_timing(self.model.consume_timing())
        self._add_model_metrics(result.metrics, rows)
        width = int(actions.shape[1])
        rewards = reward_tensor(result.rewards, width=width, name="rewards").float()
        terminations = (
            [None] * rows
            if result.terminations is None
            else list(
                reward_tensor(result.terminations, width=width, name="terminations")
                .bool()
                .unbind()
            )
        )
        aux = split_aux(result.aux, rows)
        valid = (
            [True] * rows
            if result.valid is None
            else [bool(flag) for flag in result.valid.reshape(rows).tolist()]
        )
        pending = (
            [False] * rows
            if result.pending is None
            else [bool(flag) for flag in result.pending.reshape(rows).tolist()]
        )
        return [
            RewardScore(
                rewards=rewards[index].clone(),
                terminations=None
                if terminations[index] is None
                else terminations[index].clone(),
                aux=aux[index],
                valid=valid[index],
                pending=pending[index],
            )
            for index in range(rows)
        ]


class RewardService:
    """A local or server-backed scorer answering one branch's chunk at a time.

    Args:
        model: The reward model.
        max_batch: Largest batch of chunks per ``request_metadata`` and per
            ``score`` call.
        max_delay_s: Longest a chunk waits for its batch to fill.
        max_concurrency: Calls of each kind that may run at once. Only raise it
            for a reward model whose calls are thread-safe.

    Attributes:
        awake: The reward model holds its GPUs now, so requests are scored as
            they come; the rollout worker sets it as the model wakes and sleeps.
    """

    def __init__(
        self,
        model: BaseRewardModel,
        *,
        max_batch: int,
        max_delay_s: float,
        max_concurrency: int = 1,
    ) -> None:
        options = {
            "max_batch": max_batch,
            "max_delay_s": max_delay_s,
            "max_concurrency": max_concurrency,
        }
        self.model = model
        self.awake = False
        self._requests = _Requests(model, **options)
        self._scores = _Scores(model, **options)
        self._waiting: list[tuple[PendingReward, asyncio.Future]] = []

    async def request(
        self,
        *,
        observation: dict[str, Any],
        policy_actions: torch.Tensor,
        step: WorldModelStep,
        context: WorldModelContext,
    ) -> asyncio.Future[RewardScore]:
        """Run the chunk's request metadata now; the future of its score."""
        pending = await self._requests.submit(
            RewardItem(
                observation=observation,
                policy_actions=policy_actions,
                step=step,
                context=context,
            )
        )
        if self.awake:
            return asyncio.ensure_future(self._scores.submit(pending))
        future = asyncio.get_running_loop().create_future()
        self._waiting.append((pending, future))
        return future

    @property
    def waiting(self) -> int:
        """Requests waiting for the reward model to wake."""
        return len(self._waiting)

    async def flush(self) -> None:
        """Score every waiting request (the reward model's phase)."""
        waiting, self._waiting = self._waiting, []
        scores = await asyncio.gather(
            *(self._scores.submit(pending) for pending, _ in waiting)
        )
        for (_, future), score in zip(waiting, scores, strict=True):
            future.set_result(score)

    def take_metrics(self) -> dict[str, float]:
        return {**self._requests.take_metrics(), **self._scores.take_metrics()}

    def close(self) -> None:
        self._requests.close()
        self._scores.close()


def _batch(items: list[RewardItem]) -> tuple[dict, WorldModelEnvOutput, Any, list]:
    """One batch's observations, world-model output, actions and contexts."""
    # The batch key gives every item as many frames of the same shapes.
    frames = len(items[0].step.observations)
    current_obs = stack_nested([item.observation for item in items])
    # The branches' own next contexts: request_metadata may update them.
    output = WorldModelEnvOutput(
        observations=[
            stack_nested([item.step.observations[frame] for item in items])
            for frame in range(frames)
        ],
        next_contexts=[item.step.next_context for item in items],
    )
    actions = torch.stack([item.policy_actions for item in items]).detach().cpu()
    return current_obs, output, actions, [item.context for item in items]


def metadata_rows(metadata: Mapping[str, Any], rows: int) -> list[dict[str, Any]]:
    """Split a batch's request metadata into one mapping per branch.

    Every value must hold one entry per branch (a list or tuple of ``rows``
    items, or a tensor of ``rows`` leading rows): only such metadata can be
    scored in other batches than it was requested in.
    """
    per_row: list[dict[str, Any]] = [{} for _ in range(rows)]
    for key, value in metadata.items():
        if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == rows:
            for index in range(rows):
                per_row[index][key] = value[index : index + 1]
        elif isinstance(value, list | tuple) and len(value) == rows:
            for index in range(rows):
                per_row[index][key] = [value[index]]
        else:
            raise TypeError(
                f"Reward request metadata {key!r} does not hold one entry per "
                "branch, so it cannot be scored in other batches than it was "
                "requested in."
            )
    return per_row


def merge_metadata_rows(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Join rows with a common metadata signature into one scoring batch."""
    merged: dict[str, Any] = {}
    for key in rows[0]:
        values = [row[key] for row in rows]
        if isinstance(values[0], torch.Tensor):
            merged[key] = torch.cat(values)
        else:
            merged[key] = [entry for value in values for entry in value]
    return merged


@dataclass
class PendingReward:
    """A recorded chunk waiting for its score.

    Attributes:
        item: The chunk.
        metadata: Its row of the reward model's request metadata.
    """

    item: RewardItem
    metadata: dict[str, Any]
