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

"""Per-row policy and value loss terms and their step-normalized reduction.

A row is one valid policy chunk. Every function here returns one term per
row; :func:`weighted_sum` reduces them with weights the batch plan computed
for the whole training step (see :mod:`rehearsal.training.batch`), so a step's
loss does not depend on how its rows are split into micro-batches or ranks.
Log-probabilities are chunk-level: the sum over a chunk's action elements.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


def weighted_sum(terms: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """``sum(weights * terms)``; the weights already normalize over the step."""
    return (terms * weights).sum()


def ratio_metrics(
    log_ratio: torch.Tensor, ratio: torch.Tensor, weights: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Policy diagnostics that remain meaningful for custom objectives."""
    return {
        "train/ratio": weighted_sum(ratio, weights).detach(),
        "train/ratio_abs": weighted_sum((ratio - 1).abs(), weights).detach(),
        "train/approx_kl": weighted_sum(-log_ratio, weights).detach(),
    }


@dataclass
class PolicyTerms:
    """Clipped surrogate loss of each row and the quantities behind it."""

    loss: torch.Tensor
    log_ratio: torch.Tensor
    ratio: torch.Tensor
    clipped: torch.Tensor

    def metrics(self, weights: torch.Tensor) -> dict[str, torch.Tensor]:
        """Weighted means of the usual PPO diagnostics, detached."""
        return {
            "train/policy_loss": weighted_sum(self.loss, weights).detach(),
            "train/policy_loss_abs": weighted_sum(self.loss.abs(), weights).detach(),
            **ratio_metrics(self.log_ratio, self.ratio, weights),
            "train/clip_fraction": weighted_sum(self.clipped.float(), weights).detach(),
        }


def policy_terms(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    *,
    clip_ratio_low: float,
    clip_ratio_high: float,
) -> PolicyTerms:
    """PPO clipped surrogate per row.

    Args:
        logprobs: Chunk log-probabilities under the current policy, ``[R]``.
        old_logprobs: The rollout policy's, ``[R]``.
        advantages: ``[R]``.
        clip_ratio_low: The ratio is clipped below at ``1 - clip_ratio_low``.
        clip_ratio_high: and above at ``1 + clip_ratio_high``.
    """
    log_ratio = logprobs - old_logprobs
    ratio = torch.exp(log_ratio)
    clipped_ratio = ratio.clamp(1.0 - clip_ratio_low, 1.0 + clip_ratio_high)
    unclipped_loss = -advantages * ratio
    clipped_loss = -advantages * clipped_ratio
    return PolicyTerms(
        loss=torch.max(unclipped_loss, clipped_loss),
        log_ratio=log_ratio.detach(),
        ratio=ratio.detach(),
        clipped=(unclipped_loss < clipped_loss).detach(),
    )


def huber(error: torch.Tensor, delta: float) -> torch.Tensor:
    """Huber loss ``0.5 e^2`` inside ``|e| <= delta``, linear outside."""
    absolute = error.abs()
    return torch.where(
        absolute < delta, 0.5 * error**2, delta * (absolute - 0.5 * delta)
    )


@dataclass
class ValueTerms:
    """Critic loss of each row and diagnostics."""

    loss: torch.Tensor
    values: torch.Tensor
    returns: torch.Tensor
    clipped: torch.Tensor | None = None
    entropy: torch.Tensor | None = None
    target_clipped: torch.Tensor | None = None

    def metrics(self, weights: torch.Tensor) -> dict[str, torch.Tensor]:
        """Weighted loss and the critic's diagnostics (all additive over rows)."""
        metrics = {"train/value_loss": weighted_sum(self.loss, weights).detach()}
        if self.clipped is not None:
            metrics["train/value_clip_ratio"] = weighted_sum(
                self.clipped.float(), weights
            ).detach()
        if self.entropy is not None:
            metrics["train/value_entropy"] = weighted_sum(self.entropy, weights)
        if self.target_clipped is not None:
            metrics["train/value_target_clip_fraction"] = weighted_sum(
                self.target_clipped.float(), weights
            )
        return metrics


def clipped_value_terms(
    values: torch.Tensor,
    old_values: torch.Tensor,
    returns: torch.Tensor,
    *,
    value_clip: float,
    huber_delta: float,
) -> ValueTerms:
    """The larger of the plain and the clipped Huber value loss, per row."""
    clipped_values = old_values + (values - old_values).clamp(-value_clip, value_clip)
    loss = torch.max(
        huber(returns - values, huber_delta),
        huber(returns - clipped_values, huber_delta),
    )
    return ValueTerms(
        loss=loss,
        values=values,
        returns=returns,
        clipped=((values - old_values).abs() > value_clip).detach(),
    )


def distributional_value_terms(
    logits: torch.Tensor,
    support: torch.Tensor,
    returns: torch.Tensor,
    values: torch.Tensor,
) -> ValueTerms:
    """Cross-entropy to the two bins around each return (two-hot), per row.

    The support has at least two strictly increasing centers in logit column
    order. Returns outside the support are projected onto its ends and the
    fraction of such targets is reported.
    """
    logits = logits.float()
    support = support.detach().float()
    targets = returns.detach().float()
    if not torch.isfinite(targets).all() or not torch.isfinite(logits).all():
        raise ValueError("Non-finite distributional critic target or logits.")
    clipped = targets.clamp(support[0], support[-1])
    upper = torch.searchsorted(support, clipped.contiguous()).clamp(
        1, support.numel() - 1
    )
    lower = upper - 1
    upper_weight = (clipped - support[lower]) / (support[upper] - support[lower])
    log_probs = F.log_softmax(logits, dim=-1)
    loss = -(
        (1 - upper_weight) * log_probs.gather(1, lower[:, None]).squeeze(1)
        + upper_weight * log_probs.gather(1, upper[:, None]).squeeze(1)
    )
    return ValueTerms(
        loss=loss,
        values=values.float(),
        returns=targets,
        entropy=-(log_probs.exp() * log_probs).sum(dim=-1).detach(),
        target_clipped=((targets < support[0]) | (targets > support[-1])),
    )
