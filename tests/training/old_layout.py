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

"""Random update batches in the previous actor's tensor layout, as samples.

The previous actor held an update as time-major tensors ``[H, B, ...]`` with
the episode flags shifted by one slot (``[H + 1, B, ...]``), padded slots
after a branch ends and chunk-level reductions over the ``C`` action slots.
These helpers build such batches with random flags and convert them into
:class:`Sample` branches, a compact way to get varied test samples.
"""

from __future__ import annotations

import torch

from rehearsal.rollout.sample import ChunkStep, Sample


def compute_loss_mask(dones: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Slots before a branch's first done; ``dones`` is ``[H + 1, B, C]``."""
    steps, branches, slots = dones.shape[0] - 1, dones.shape[1], dones.shape[2]
    flat = dones.transpose(1, 2).reshape(-1, branches)[-(steps * slots + 1) :]
    mask = (flat.cumsum(dim=0) == 0)[:-1].reshape(steps, slots, branches)
    mask = mask.transpose(1, 2)
    return mask, mask.sum(dim=(0, 2), keepdim=True).expand_as(mask)


def synthetic_batch(
    *,
    branches: int,
    grpo: bool,
    seed: int,
    horizon: int = 2,
    slots: int = 20,
    action_dim: int = 14,
    group_size: int = 4,
) -> dict[str, torch.Tensor]:
    """A random actor batch shaped like the old actor's, flags at random slots."""
    generator = torch.Generator().manual_seed(seed)
    terminations = torch.zeros(horizon + 1, branches, slots, dtype=torch.bool)
    truncations = torch.zeros_like(terminations)
    for branch in range(branches):
        for chunk in range(horizon):
            draw = float(torch.rand((), generator=generator))
            slot = int(torch.randint(slots, (), generator=generator))
            if draw < 0.25:
                terminations[chunk + 1, branch, slot] = True
                break
            if draw < 0.35:
                truncations[chunk + 1, branch, slot] = True
                break
    dones = terminations | truncations
    loss_mask, loss_mask_sum = compute_loss_mask(dones)
    rewards = torch.zeros(horizon, branches, slots)
    rewards[..., -1] = torch.rand(horizon, branches, generator=generator)
    rewards += 0.01 * torch.randn(horizon, branches, slots, generator=generator)
    batch = {
        "rewards": rewards,
        "terminations": terminations,
        "truncations": truncations,
        "dones": dones,
        "loss_mask": loss_mask.any(dim=-1, keepdim=True),
        "loss_mask_sum": loss_mask_sum[..., -1:],
        "prev_logprobs": torch.randn(
            horizon, branches, slots, action_dim, generator=generator
        ),
    }
    if grpo:
        groups = branches // group_size
        group = torch.arange(groups).repeat_interleave(group_size)
        task = group % 3
        batch["grpo_group_id"] = torch.stack(
            [group, torch.zeros_like(group), torch.zeros_like(group)], dim=-1
        ).expand(horizon, -1, -1)
        batch["grpo_member_id"] = (
            torch.arange(group_size).repeat(groups)[:, None].expand(horizon, -1, -1)
        )
        batch["grpo_anchor_id"] = torch.stack([task, group, 40 * group], dim=-1).expand(
            horizon, -1, -1
        )
        batch["task_id"] = task.expand(horizon, -1)
    else:
        batch["prev_values"] = torch.rand(horizon + 1, branches, 1, generator=generator)
    return batch


def samples_from_batch(batch: dict[str, torch.Tensor]) -> list[Sample]:
    """One :class:`Sample` per branch of an old actor batch."""
    valid = batch["loss_mask"][..., 0]
    horizon, branches = valid.shape
    grpo = "grpo_group_id" in batch
    # GRPO batches may still carry the rollout's placeholder values; the old
    # actor drops them, and so do the samples.
    values = None if grpo else batch.get("prev_values")
    samples = []
    for branch in range(branches):
        length = int(valid[:, branch].sum())
        steps = []
        for chunk in range(length):
            steps.append(
                ChunkStep(
                    policy_inputs={"row": torch.tensor([branch, chunk])},
                    actions=torch.zeros(1),
                    logprob=batch["prev_logprobs"][chunk, branch].sum().float(),
                    value=None if values is None else values[chunk, branch, 0],
                    reward=float(batch["rewards"][chunk, branch].sum()),
                    terminated=bool(batch["terminations"][chunk + 1, branch].any()),
                    truncated=bool(batch["truncations"][chunk + 1, branch].any()),
                    policy_version=0,
                )
            )
        samples.append(
            Sample(
                uid=f"b{branch}",
                group=(
                    tuple(int(x) for x in batch["grpo_group_id"][0, branch])
                    if grpo
                    else (branch,)
                ),
                member=int(batch["grpo_member_id"][0, branch, 0]) if grpo else 0,
                task_id=int(batch["task_id"][0, branch]) if "task_id" in batch else 0,
                steps=steps,
                embodiment="robodojo",
                bootstrap_value=None if values is None else values[length, branch, 0],
            )
        )
    return samples
