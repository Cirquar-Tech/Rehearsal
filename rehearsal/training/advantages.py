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

"""Advantages and returns for one update's samples, computed once, centrally.

Everything here works on whole :class:`~rehearsal.rollout.sample.Sample` branches
before any data-parallel split, so statistics (advantage normalization, GRPO
group scores, reward filtering) never depend on how branches land on actor
ranks. Rewards, values and log-probabilities are chunk-level: one per policy
chunk.

GAE follows the established conventions: a termination is a true terminal
(no bootstrap); a truncation ends the episode and, unless
``bootstrap_on_truncation``, also blocks the bootstrap; a branch cut at its
chunk budget bootstraps from ``Sample.bootstrap_value``. GRPO scores a branch
by the undiscounted sum of its chunk rewards and normalizes within its group
by the sample standard deviation.
PPO with :func:`sequence_advantage` subtracts the critic's initial value from
the branch score and shares the result across all valid chunks.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

from rehearsal.rollout.sample import Sample
from rehearsal.training.functions import resolve_function


def _rollout_data(
    samples: list[Sample], cfg: Mapping[str, Any], *, critic: bool
) -> dict[str, Any]:
    """Pad one update to its longest branch before any rank split."""
    count = len(samples)
    horizon = max(sample.length for sample in samples)
    rewards = torch.zeros(count, horizon, dtype=torch.float64)
    valid = torch.zeros(count, horizon, dtype=torch.bool)
    terminated = torch.zeros_like(valid)
    truncated = torch.zeros_like(valid)
    values = torch.zeros_like(rewards) if critic else None
    bootstrap = torch.zeros(count, dtype=torch.float64) if cfg["bootstrap"] else None
    for row, sample in enumerate(samples):
        for col, step in enumerate(sample.steps):
            rewards[row, col] = step.reward
            valid[row, col] = True
            terminated[row, col] = step.terminated
            truncated[row, col] = step.truncated
            if critic:
                if step.value is None:
                    raise ValueError(
                        f"Missing critic value in branch {sample.uid}, chunk {col}."
                    )
                values[row, col] = float(step.value)
        if bootstrap is not None and not sample.steps[-1].terminated:
            if sample.bootstrap_value is None:
                raise ValueError(f"Missing bootstrap value in branch {sample.uid}.")
            bootstrap[row] = float(sample.bootstrap_value)
    value_valid = None
    if critic:
        value_valid = first_chunks(valid) if cfg["value_chunks"] == "first" else valid
    return {
        "samples": samples,
        "rewards": rewards,
        "valid": valid,
        "terminated": terminated,
        "truncated": truncated,
        "values": values,
        "value_valid": value_valid,
        "bootstrap": bootstrap,
        "lengths": valid.sum(dim=1),
        "task_ids": torch.tensor([sample.task_id for sample in samples]),
        "metrics": {},
        "extra": {},
    }


def gae(cfg: Mapping[str, Any], rollout_data: dict[str, Any]) -> None:
    """Generalized advantage estimation per branch, before whitening."""
    rewards = rollout_data["rewards"]
    values = rollout_data["values"]
    if values is None:
        raise ValueError("GAE needs critic values.")
    valid = rollout_data["valid"]
    terminated = rollout_data["terminated"]
    gamma = cfg["gamma"]
    gae_lambda = cfg["gae_lambda"]
    count, horizon = rewards.shape
    # Next chunk's value, or the bootstrap after the last valid chunk.
    next_values = torch.zeros_like(values)
    next_values[:, :-1] = values[:, 1:]
    rows = torch.arange(count)
    last = rollout_data["lengths"] - 1
    ended = terminated | rollout_data["truncated"]
    blocked = terminated if cfg["bootstrap_on_truncation"] else ended
    bootstrapped = ~blocked[rows, last]
    if bootstrapped.any():
        if rollout_data["bootstrap"] is None:
            raise ValueError(
                "GAE needs algorithm.bootstrap=true for unfinished branches."
            )
        next_values[rows, last] = rollout_data["bootstrap"]
    advantages = torch.zeros_like(rewards)
    carry = torch.zeros(count, dtype=rewards.dtype)
    for k in reversed(range(horizon)):
        delta = (
            rewards[:, k] + gamma * next_values[:, k] * (~blocked[:, k]) - values[:, k]
        )
        carry = delta + gamma * gae_lambda * (~ended[:, k]) * carry
        carry = torch.where(valid[:, k], carry, 0.0)
        advantages[:, k] = carry
    returns = torch.where(valid, advantages + values, 0.0)
    rollout_data["advantages"] = advantages
    rollout_data["returns"] = returns

    metrics = rollout_data["metrics"]
    for name, tensor in (
        ("return", returns),
        ("value", values),
        ("advantage", advantages),
    ):
        chunks = tensor[valid]
        metrics[f"rollout/advantage/{name}_mean"] = float(chunks.mean())
        metrics[f"rollout/advantage/{name}_std"] = float(chunks.std(correction=0))
    if bootstrapped.any():
        metrics["rollout/advantage/bootstrap_value_mean"] = float(
            rollout_data["bootstrap"][bootstrapped].mean()
        )


def whiten(
    values: torch.Tensor,
    valid: torch.Tensor,
    *,
    task_ids: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Subtract the mean and divide by the sample std of the valid entries.

    A single valid entry is only centered. With ``task_ids`` (one per row)
    each task is whitened on its own, skipping division for a degenerate
    standard deviation. In a run over several embodiments task ids number
    ``(embodiment, task)`` pairs, so each embodiment's tasks stay apart.
    """
    out = values.clone()
    if task_ids is None:
        selected = values[valid]
        if selected.numel():
            out = values - selected.mean()
            if selected.numel() > 1:
                out = out / (selected.std() + eps)
        return torch.where(valid, out, 0.0)
    for task in task_ids.unique().tolist():
        rows = task_ids == task
        mask = valid & rows[:, None]
        selected = values[mask]
        if not selected.numel():
            continue
        centered = values - selected.mean()
        std = selected.std() if selected.numel() > 1 else torch.tensor(math.nan)
        if math.isfinite(float(std)) and float(std) > eps:
            centered = centered / (std + eps)
        out = torch.where(mask, centered, out)
    return torch.where(valid, out, 0.0)


def groups_of(samples: Sequence[Sample]) -> list[list[int]]:
    """Indices of each group's members, in member order (groups come whole
    from the rollout)."""
    groups: dict[tuple[int, ...], list[int]] = defaultdict(list)
    for index, sample in enumerate(samples):
        groups[sample.group].append(index)
    return [
        sorted(members, key=lambda i: samples[i].member) for members in groups.values()
    ]


def filter_groups(
    samples: Sequence[Sample], *, lower: float, upper: float
) -> list[Sample]:
    """Keep the groups whose mean branch score lies in ``[lower, upper]``."""
    kept = []
    for members in groups_of(samples):
        mean = sum(samples[i].score for i in members) / len(members)
        if lower <= mean <= upper:
            kept.extend(samples[i] for i in members)
    return kept


def _select_branches(data: dict[str, Any], rows: list[int]) -> None:
    """Keep sample order and trim padding to the longest retained branch."""
    samples = data["samples"] = [data["samples"][i] for i in rows]
    horizon = max(sample.length for sample in samples)
    for key in ("lengths", "task_ids", "bootstrap"):
        if data[key] is not None:
            data[key] = data[key][rows]
    for key in (
        "valid",
        "terminated",
        "truncated",
        "rewards",
        "values",
        "value_valid",
        "returns",
    ):
        if data.get(key) is not None:
            data[key] = data[key][rows, :horizon]
    data["extra"] = {k: x[rows, :horizon] for k, x in data["extra"].items()}


def grpo(cfg: Mapping[str, Any], rollout_data: dict[str, Any]) -> None:
    """Share each branch's group-relative advantage across its valid chunks."""
    # The sample standard deviation needs at least two valid group members.
    samples = rollout_data["samples"]
    sizes = Counter(sample.group for sample in samples)
    lone = sum(size == 1 for size in sizes.values())
    if lone:
        rows = [i for i, sample in enumerate(samples) if sizes[sample.group] > 1]
        if not rows:
            raise ValueError("GRPO found no group with two valid reward branches.")
        _select_branches(rollout_data, rows)
        samples = rollout_data["samples"]
    epsilon = cfg["grpo"]["advantage_epsilon"]
    scores = torch.tensor([sample.score for sample in samples], dtype=torch.float64)
    advantages = torch.zeros_like(scores)
    stds, ranges, means = [], [], []
    for members in groups_of(samples):
        group = scores[members]
        std = group.std(correction=1)
        advantages[members] = (group - group.mean()) / (std + epsilon)
        stds.append(float(std))
        ranges.append(float(group.max() - group.min()))
        means.append(float(group.mean()))
    rollout_data["advantages"] = torch.where(
        rollout_data["valid"], advantages[:, None], 0.0
    )
    rollout_data["metrics"].update(
        {
            "train/groups": float(len(stds)),
            "rollout/filter/invalid_reward_groups": rollout_data["empty_groups"] + lone,
            "rollout/advantage/group_reward_mean": sum(means) / len(means),
            "rollout/advantage/group_reward_std": sum(stds) / len(stds),
            "rollout/advantage/group_reward_range": sum(ranges) / len(ranges),
            "rollout/advantage/zero_variance_group_fraction": sum(s == 0 for s in stds)
            / len(stds),
        }
    )


def first_chunks(valid: torch.Tensor) -> torch.Tensor:
    """``[N, K]`` mask of each branch's first valid chunk."""
    first = torch.zeros_like(valid)
    first[:, 0] = valid[:, 0]
    return first


def sequence_advantage(cfg: Mapping[str, Any], rollout_data: dict[str, Any]) -> None:
    """Share each branch's undiscounted return minus its initial value."""
    valid = rollout_data["valid"]
    if rollout_data["values"] is None:
        raise ValueError("sequence_advantage needs critic values.")
    values = rollout_data["values"][:, 0]
    scores = torch.where(valid, rollout_data["rewards"], 0.0).sum(dim=1)
    rollout_data["advantages"] = torch.where(valid, (scores - values)[:, None], 0.0)
    rollout_data["returns"] = torch.where(
        rollout_data["value_valid"], scores[:, None], 0.0
    )
    rollout_data["metrics"].update(
        {
            "rollout/advantage/sequence_reward_mean": float(scores.mean()),
            "rollout/advantage/initial_value_mean": float(values.mean()),
            "rollout/advantage/initial_value_abs_error": float(
                (scores - values).abs().mean()
            ),
        }
    )


@dataclass
class Advantages:
    """Per-chunk targets for the kept samples, ``[N, K]`` with ``valid``.

    ``value_valid`` marks the chunks whose value learns its return (every valid
    chunk or the first one, ``None`` without a critic).
    ``extra`` carries optional per-chunk tensors to the policy loss.
    """

    samples: list[Sample]
    advantages: torch.Tensor
    returns: torch.Tensor | None
    valid: torch.Tensor
    metrics: dict[str, float]
    value_valid: torch.Tensor | None = None
    extra: dict[str, torch.Tensor] = field(default_factory=dict)


def ignore_invalid_rewards(samples: Sequence[Sample]) -> tuple[list[Sample], int]:
    """Keep valid branches and count groups that lost all their members."""
    valid = [sample for sample in samples if sample.reward_valid]
    if not valid:
        raise ValueError("Every branch of the update had an invalid reward.")
    if len(valid) == len(samples):
        return valid, 0
    empty = {s.group for s in samples} - {s.group for s in valid}
    return valid, len(empty)


def _check_targets(
    path: str, data: dict[str, Any], valid: torch.Tensor, *, critic: bool
) -> None:
    """Check the plugin tensors before whitening and indexing away padding."""
    for key in ("advantages", "returns") if critic else ("advantages",):
        x = data.get(key)
        if (
            not isinstance(x, torch.Tensor)
            or x.device.type != "cpu"
            or x.shape != valid.shape
        ):
            raise ValueError(
                f"algorithm.advantage_fn={path} must set {key!r} to a CPU tensor "
                f"with shape {tuple(valid.shape)}."
            )
    for key, x in data["extra"].items():
        if (
            not isinstance(x, torch.Tensor)
            or x.device.type != "cpu"
            or x.shape[:2] != valid.shape
        ):
            raise ValueError(
                f"algorithm.advantage_fn={path} extra[{key!r}] must be a CPU tensor "
                f"with leading dimensions {tuple(valid.shape)}."
            )


def compute_advantages(
    samples: Sequence[Sample], cfg: Mapping[str, Any], *, critic: bool
) -> Advantages:
    """Filter branches, run the selected formula once and whiten if requested.

    ``cfg`` is the complete resolved algorithm section. The function writes
    ``advantages`` and, with a critic, ``returns`` into the padded rollout data.
    """
    kept, empty_groups = ignore_invalid_rewards(samples)
    if cfg["filter_rewards"]:
        kept = filter_groups(
            kept,
            lower=cfg["rewards_lower_bound"],
            upper=cfg["rewards_upper_bound"],
        )
        if not kept:
            raise ValueError("Reward filtering dropped every group of the update.")

    data = _rollout_data(kept, cfg, critic=critic)
    data["empty_groups"] = empty_groups
    path = cfg["advantage_fn"]
    estimate = resolve_function(path, kind="algorithm.advantage_fn")
    estimate(cfg, data)
    valid = data["valid"]
    _check_targets(path, data, valid, critic=critic)
    metrics = {key: float(value) for key, value in data["metrics"].items()}
    if cfg["filter_rewards"]:
        metrics["rollout/filter/kept_branch_fraction"] = len(data["samples"]) / len(
            samples
        )
    # Targets are fixed across ranks and epochs. A plugin may have derived
    # them with autograd, but no backward can cross the driver boundary.
    advantages = data["advantages"].detach()
    if cfg["normalize_advantages"]:
        advantages = whiten(
            advantages.double(),
            valid,
            task_ids=data["task_ids"]
            if cfg["advantage_normalize_scope"] == "task"
            else None,
        )
    return Advantages(
        samples=data["samples"],
        advantages=advantages.float(),
        returns=data["returns"].detach().float() if critic else None,
        valid=valid,
        metrics=metrics,
        value_valid=data["value_valid"],
        extra={key: value.detach() for key, value in data["extra"].items()},
    )
