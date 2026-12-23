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

"""What one micro-batch contributes to its step's loss and metrics.

A :class:`MicroBatch` carries rows of one rank with their step-normalized
weights. An :class:`Objective` (selected by ``algorithm.objective``) turns it
into the micro-batch's share of the step loss and *additive* metric sums:
each is a weighted sum (or a moment sum), so adding them over micro-batches
and all-reducing over ranks yields the exact step value, independent of the
split. :func:`finish_metrics` turns the reduced sums into reported metrics.

PPO and GRPO use a clipped surrogate by default. A policy loss function can
replace the actor term. Policies with a value head also train the critic.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields
from functools import partial
from typing import Any, Protocol

import torch

from rehearsal.core.policy import PolicyBackend, RowOutputs
from rehearsal.training.functions import resolve_function
from rehearsal.training.losses import (
    clipped_value_terms,
    distributional_value_terms,
    policy_terms,
    ratio_metrics,
    weighted_sum,
)


class ObjectiveSettings(Protocol):
    """Settings the driver sends to each rank to build the objective."""

    def build(self) -> Objective: ...


@dataclass(frozen=True)
class LossConfig:
    """The complete algorithm section and whether a critic trains with the actor."""

    algorithm: Mapping[str, Any]
    critic: bool

    def build(self) -> PolicyGradient:
        return PolicyGradient(self)


@dataclass
class MicroBatch:
    """Rows of one micro-batch on one rank.

    Attributes:
        policy_inputs: Stacked inputs of the policy's training forward.
        old_logprobs: Rollout chunk log-probabilities, ``[R]``.
        advantages: ``[R]``.
        weights: Step-normalized row weights, ``[R]``.
        value_weights: Step-normalized value-loss weights, ``[R]`` (with a
            critic): zero on rows whose value does not learn.
        returns: Value targets, ``[R]`` (with a critic).
        old_values: Rollout values, ``[R]`` (with a critic).
        embodiments: The run's embodiments in sorted order.
        embodiment: Each row's index into ``embodiments``, ``[R]``.
        extra: Per-row tensors provided by the advantage function.
    """

    policy_inputs: dict[str, Any]
    old_logprobs: torch.Tensor
    advantages: torch.Tensor
    weights: torch.Tensor
    embodiments: tuple[str, ...]
    embodiment: torch.Tensor
    value_weights: torch.Tensor | None = None
    returns: torch.Tensor | None = None
    old_values: torch.Tensor | None = None
    extra: dict[str, torch.Tensor] = field(default_factory=dict)

    def to(self, device: torch.device) -> MicroBatch:
        def move(value: Any) -> Any:
            if isinstance(value, torch.Tensor):
                return value.to(device, non_blocking=True)
            if isinstance(value, Mapping):
                return {key: move(item) for key, item in value.items()}
            return value

        return MicroBatch(**{f.name: move(getattr(self, f.name)) for f in fields(self)})


#: Prefix of an embodiment's metric sums and their weights
#: (:func:`embodiment_sums`), which :func:`finish_metrics` turns into means.
EMBODIMENT_SUMS = "train/_embodiment/"
CUSTOM_METRICS = "train/custom/"


def embodiment_sums(
    metrics: Callable[[torch.Tensor], dict[str, torch.Tensor]],
    weights: torch.Tensor,
    batch: MicroBatch,
) -> dict[str, torch.Tensor]:
    """Each embodiment's share of ``metrics(weights)``:
    the weighted sums over its rows, and their weight. Every embodiment of
    the run gets its keys, so every rank reduces the same ones."""
    sums = {}
    for position, name in enumerate(batch.embodiments):
        own = torch.where(batch.embodiment == position, weights, 0.0)
        total = own.sum().detach()
        for key, value in metrics(own).items():
            metric = f"{EMBODIMENT_SUMS}{name}/{key.removeprefix('train/')}"
            sums[metric] = value
            sums[f"{metric}/_weight"] = total
    return sums


def _coefficient(algorithm: Mapping[str, Any], key: str) -> float:
    try:
        return float(algorithm[key])
    except (TypeError, ValueError) as error:
        raise ValueError(f"algorithm.{key} must be a number.") from error


def _value_loss(
    outputs: RowOutputs, batch: MicroBatch, algorithm: Mapping[str, Any]
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Value targets use their own step weights, including all-zero micro-batches."""
    returns = batch.returns.float()
    if outputs.value_logits is not None:
        value = distributional_value_terms(
            outputs.value_logits, outputs.value_support, returns, outputs.values
        )
    else:
        value = clipped_value_terms(
            outputs.values,
            batch.old_values.float(),
            returns,
            value_clip=_coefficient(algorithm, "value_clip"),
            huber_delta=_coefficient(algorithm, "huber_delta"),
        )
    value_weights = batch.value_weights.float()
    loss = weighted_sum(value.loss, value_weights)
    sums = value.metrics(value_weights)
    sums.update(embodiment_sums(value.metrics, value_weights, batch))
    learns = value_weights > 0
    residual = (returns - value.values.detach()).double()[learns]
    target = returns.double()[learns]
    sums.update(
        {
            "train/_value_count": torch.tensor(
                float(target.numel()), dtype=torch.float64
            ),
            "train/_value_returns_sum": target.sum(),
            "train/_value_returns_sq_sum": target.square().sum(),
            "train/_value_residual_sum": residual.sum(),
            "train/_value_residual_sq_sum": residual.square().sum(),
        }
    )
    return loss, sums


class Objective(Protocol):
    """A training objective, built from the algorithm's settings."""

    def loss(
        self, module: Any, backend: PolicyBackend, batch: MicroBatch
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """The micro-batch's share of the step loss and its metric sums."""


class PolicyGradient:
    """One training forward, a configurable actor loss and an optional critic."""

    def __init__(self, cfg: LossConfig) -> None:
        self.cfg = cfg
        path = cfg.algorithm["policy_loss_fn"]
        self.policy_loss_fn = (
            None
            if path is None
            else resolve_function(path, kind="algorithm.policy_loss_fn")
        )

    @staticmethod
    def settings(algorithm: Mapping[str, Any], *, critic: bool) -> LossConfig:
        settings = dict(algorithm)
        if settings["policy_loss_fn"] is not None:
            resolve_function(
                settings["policy_loss_fn"], kind="algorithm.policy_loss_fn"
            )
        else:
            for key in ("clip_ratio_low", "clip_ratio_high"):
                settings[key] = _coefficient(algorithm, key)
        return LossConfig(algorithm=settings, critic=critic)

    def loss(self, module, backend, batch):
        outputs = backend.forward_rows(
            module, batch.policy_inputs, with_values=self.cfg.critic
        )
        return self.micro_batch_loss(outputs, batch)

    def micro_batch_loss(
        self, outputs: RowOutputs, batch: MicroBatch
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """The micro-batch's share of the step loss and its additive metric sums."""
        algorithm = self.cfg.algorithm
        weights = batch.weights.float()
        if self.policy_loss_fn is None:
            policy = policy_terms(
                outputs.logprobs,
                batch.old_logprobs.float(),
                batch.advantages.float(),
                clip_ratio_low=algorithm["clip_ratio_low"],
                clip_ratio_high=algorithm["clip_ratio_high"],
            )
            loss = weighted_sum(policy.loss, weights)
            sums = {}
            diagnostics = policy.metrics
        else:
            loss, sums = self._custom_loss(outputs, batch, weights)
            # A user scalar cannot be attributed to individual embodiments.
            log_ratio = outputs.logprobs.detach() - batch.old_logprobs.float()
            diagnostics = partial(ratio_metrics, log_ratio, log_ratio.exp())
        sums.update(diagnostics(weights))
        sums.update(embodiment_sums(diagnostics, weights, batch))
        if self.cfg.critic:
            value_loss, value_sums = _value_loss(outputs, batch, algorithm)
            loss = loss + value_loss
            sums.update(value_sums)
        return loss, sums

    def _custom_loss(
        self, outputs: RowOutputs, batch: MicroBatch, weights: torch.Tensor
    ):
        def reduce(terms: torch.Tensor) -> torch.Tensor:
            if not isinstance(terms, torch.Tensor) or terms.shape != weights.shape:
                raise ValueError(
                    "algorithm.policy_loss_fn reduce expects a tensor of shape "
                    f"{tuple(weights.shape)}, one term per row."
                )
            return weighted_sum(terms, weights)

        loss, metrics = self.policy_loss_fn(
            self.cfg.algorithm,
            vars(batch).copy(),
            {"logprobs": outputs.logprobs, "extra": outputs.extra},
            reduce,
        )
        if not isinstance(loss, torch.Tensor) or loss.ndim != 0:
            raise ValueError(
                "algorithm.policy_loss_fn must return a scalar loss tensor."
            )
        if torch.is_grad_enabled() and not loss.requires_grad:
            raise ValueError("algorithm.policy_loss_fn returned a detached loss.")
        sums = {"train/policy_loss": loss.detach()}
        for key, value in metrics.items():
            if not isinstance(value, torch.Tensor):
                value = weights.new_full((), value, dtype=torch.float64)
            if value.ndim != 0:
                raise ValueError(
                    f"algorithm.policy_loss_fn metric {key!r} must be a scalar."
                )
            sums[f"{CUSTOM_METRICS}{key}"] = value.detach()
        return loss, sums


def finish_metrics(sums: Mapping[str, float]) -> dict[str, float]:
    """Reported metrics from reduced sums (explained variance from moments;
    an embodiment's metrics, ``train/<embodiment>/...``, as the means over
    its rows, when the step had any)."""
    metrics = {
        key: float(value)
        for key, value in sums.items()
        if "/_" not in key or key.startswith(CUSTOM_METRICS)
    }
    for key, value in sums.items():
        if key.startswith(EMBODIMENT_SUMS) and not key.endswith("/_weight"):
            weight = float(sums[f"{key}/_weight"])
            if weight > 0:
                name = key.removeprefix(EMBODIMENT_SUMS)
                metrics[f"train/{name}"] = float(value) / weight
    count = float(sums.get("train/_value_count", 0.0))
    if count > 0:
        returns_var = (
            sums["train/_value_returns_sq_sum"] / count
            - (sums["train/_value_returns_sum"] / count) ** 2
        )
        residual_var = (
            sums["train/_value_residual_sq_sum"] / count
            - (sums["train/_value_residual_sum"] / count) ** 2
        )
        metrics["train/value_explained_variance"] = (
            float(1 - residual_var / returns_var) if returns_var > 0 else float("nan")
        )
        target_mean = sums["train/_value_returns_sum"] / count
        metrics["train/value_target_mean"] = float(target_mean)
        metrics["train/value_mean"] = float(
            target_mean - sums["train/_value_residual_sum"] / count
        )
    return metrics
