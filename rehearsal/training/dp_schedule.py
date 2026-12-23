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

"""Schedule complete branches on data-parallel ranks from CPU metadata only."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from random import Random

import torch

Node = tuple[str, str]
# Branch indices by optimizer step and rank, for one epoch.
Layout = list[list[list[int]]]


@dataclass
class Step:
    parts: list[list[int]]
    micro_batches: int


def steps_per_epoch(
    branches: int, rows: int, branches_per_step: int | None, rows_per_step: int | None
) -> int:
    """Size each epoch from the retained branches or rows, including the tail."""
    if branches_per_step is not None:
        return max(1, round(branches / branches_per_step))
    if rows_per_step is None:
        raise ValueError("Specify branches_per_step or rows_per_step.")
    return min(branches, max(1, round(rows / rows_per_step)))


def assign_branches(
    lengths: torch.Tensor,
    world_size: int,
    home: torch.Tensor | None = None,
    *,
    min_branches: int = 0,
    trainer_nodes: Sequence[Node] | None = None,
) -> torch.Tensor:
    """Balance row counts while reserving a branch for each rank and step."""
    sizes = lengths.tolist()
    ranks = range(world_size)
    load = [0] * world_size
    owner = [0] * len(sizes)
    counts = [0] * world_size
    # A small policy pool may put thousands of branches on one trainer.
    # Select a length to move without rescanning every branch each time.
    buckets: list[dict[int, list[int]]] = [defaultdict(list) for _ in ranks]

    def put(b: int, rank: int) -> None:
        owner[b] = rank
        buckets[rank][sizes[b]].append(b)
        counts[rank] += 1
        load[rank] += sizes[b]

    if home is None:
        for b in sorted(range(len(sizes)), key=sizes.__getitem__, reverse=True):
            put(b, min(ranks, key=load.__getitem__))
    else:
        for b, rank in enumerate(home.tolist()):
            put(b, rank)

    def balance(group: Sequence[int]) -> None:
        while True:
            donors = [r for r in group if counts[r] > min_branches]
            if not donors:
                return
            short = [r for r in group if counts[r] < min_branches]
            dst = min(short or group, key=load.__getitem__)
            src = max(donors, key=load.__getitem__)
            gap = load[src] - load[dst]
            # Filling a missing slot takes priority even if it costs locality
            # or widens the row gap. Otherwise only move to narrow the gap.
            available = buckets[src]
            if short:
                size = min(available, key=lambda n: abs(gap - 2 * n))
            else:
                size = max((n for n in available if n < gap), default=None)
                if size is None:
                    return
            put(available[size].pop(), dst)
            if not available[size]:
                del available[size]
            counts[src] -= 1
            load[src] -= size

    if trainer_nodes is not None and home is not None:
        nodes = defaultdict(list)
        for rank, node in enumerate(trainer_nodes):
            nodes[node].append(rank)
        for group in nodes.values():
            balance(group)
    balance(ranks)
    return torch.tensor(owner, dtype=torch.long)


def _balanced_steps(
    sizes: list[int], owner: torch.Tensor, ranks: int, steps: int
) -> Layout:
    """Spread lengths within each rank, rotating the extra branches across steps."""
    members = [[] for _ in range(ranks)]
    for branch, rank in enumerate(owner.tolist()):
        members[rank].append(branch)
    layout: Layout = [[] for _ in range(steps)]
    cursor = 0
    for branches in members:
        branches.sort(key=sizes.__getitem__, reverse=True)
        parts = [[] for _ in range(steps)]
        load = [0] * steps
        # Give each step one branch per round. The lightest step picks first.
        for start in range(0, len(branches), steps):
            order = sorted(range(steps), key=load.__getitem__)
            for step, b in zip(order, branches[start : start + steps]):
                parts[step].append(b)
                load[step] += sizes[b]
        # Pair heavy parts across ranks within a quota. Rotate the larger
        # quotas so global branch counts differ by at most one.
        order = sorted(
            range(steps), key=lambda i: (len(parts[i]), load[i]), reverse=True
        )
        for offset, i in enumerate(order):
            layout[(cursor + offset) % steps].append(parts[i])
        cursor = (cursor + len(branches)) % steps
    return layout


def _by_length(
    sizes: list[int],
    ranks: int,
    steps: int,
    preferred: list[int],
    nodes: Sequence[Node] | None,
) -> Layout:
    """One global retry. Give each rank one branch from each group of similar lengths."""
    ordered = sorted(range(len(sizes)), key=sizes.__getitem__, reverse=True)
    base, extra = divmod(len(sizes), steps)
    layout: Layout = []
    start = 0
    for step in range(steps):
        stop = start + base + (step < extra)
        parts = [[] for _ in range(ranks)]
        load = [0] * ranks
        while start < stop:
            end = min(start + ranks, stop)
            # Pair the next longest branch with the lightest free rank.
            # Break ties by home, then node, reserving other branches' homes.
            group = ordered[start:end]
            reserved = {preferred[b] for b in group}
            free = set(range(ranks))
            for b in group:
                src = preferred[b]
                dst = min(
                    free,
                    key=lambda r: (
                        load[r],
                        r != src,
                        r in reserved,
                        nodes is not None and nodes[src] != nodes[r],
                        r,
                    ),
                )
                free.remove(dst)
                parts[dst].append(b)
                load[dst] += sizes[b]
            start = end
        layout.append(parts)
    return layout


def _pack(
    layout: Layout, sizes: list[int], limit: int, *, required: bool = False
) -> list[Step] | None:
    """Each rank must have enough rows for the same number of nonempty micros."""
    result = []
    for step, parts in enumerate(layout):
        loads = [sum(sizes[b] for b in part) for part in parts]
        count = -(-max(loads) // limit)
        if min(loads) < count:
            if not required:
                return None
            raise ValueError(
                f"No aligned layout found for step {step}: rows per rank {loads}, "
                f"branch quotas {list(map(len, parts))}, micro_batch_rows={limit}, "
                f"required micro-batches={count}. Try larger micro-batches or fewer ranks."
            )
        result.append(Step(parts, count))
    return result


def _epochs(
    steps: list[Step], sizes: list[int], owner: torch.Tensor, epochs: int, seed: int
) -> list[Step]:
    """Shuffle equal-length branches and equal-size steps without replanning."""
    pools = defaultdict(list)
    for b, rank in enumerate(owner.tolist()):
        pools[rank, sizes[b]].append(b)
    # The larger steps, if any, must still precede the smaller ones.
    split = len(sizes) % len(steps)
    schedule = []
    for epoch in range(epochs):
        rng = Random(seed + 1_000_003 * epoch)
        indices = list(range(len(sizes)))
        for pool in pools.values():
            shuffled = pool.copy()
            rng.shuffle(shuffled)
            for b, other in zip(pool, shuffled, strict=True):
                indices[b] = other
        for block in (steps[:split], steps[split:]):
            rng.shuffle(block)
            for step in block:
                parts = [[indices[b] for b in part] for part in step.parts]
                schedule.append(Step(parts, step.micro_batches))
    return schedule


def build_dp_schedule(
    lengths: torch.Tensor,
    *,
    branches_per_step: int | None = None,
    rows_per_step: int | None = None,
    update_epochs: int,
    world_size: int,
    micro_batch_rows: int,
    seed: int,
    home: torch.Tensor | None = None,
    trainer_nodes: Sequence[Node] | None = None,
) -> tuple[torch.Tensor, list[Step]]:
    """Plan all epochs before publishing inputs, with one owner per branch."""
    sizes = lengths.tolist()
    branches = len(sizes)
    num_steps = steps_per_epoch(branches, sum(sizes), branches_per_step, rows_per_step)
    if branches < num_steps * world_size:
        raise ValueError(
            f"{num_steps} steps on {world_size} ranks require at least "
            f"{num_steps * world_size} branches, got {branches}. "
            f"At most {branches // world_size} steps can run on these ranks."
        )
    owner = assign_branches(
        lengths, world_size, home, min_branches=num_steps, trainer_nodes=trainer_nodes
    )
    layout = _balanced_steps(sizes, owner, world_size, num_steps)
    steps = _pack(layout, sizes, micro_batch_rows)
    if steps is None:
        # Existing owners cannot align their micro-batches with this partition.
        # Try one joint assignment before any rank gets its inputs.
        preferred = owner if home is None else home
        layout = _by_length(
            sizes, world_size, num_steps, preferred.tolist(), trainer_nodes
        )
        steps = _pack(layout, sizes, micro_batch_rows, required=True)
        for parts in layout:
            for rank, part in enumerate(parts):
                owner[part] = rank
    return owner, _epochs(steps, sizes, owner, update_epochs, seed)
