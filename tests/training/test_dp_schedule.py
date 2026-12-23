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

"""Data-parallel schedules as executed by the ranks, without loading models."""

from itertools import product
from math import ceil

import pytest
import torch
from _fakes.algorithm import loss_config

from rehearsal.core.policy import RowOutputs
from rehearsal.training.batch import TrainRows, rank_plans
from rehearsal.training.dp_schedule import build_dp_schedule


def _rows(lengths):
    sample = torch.tensor([i for i, n in enumerate(lengths) for _ in range(n)])
    return TrainRows(
        sample=sample,
        embodiments=("robodojo",),
        embodiment=torch.zeros_like(sample),
        chunk=torch.tensor([c for n in lengths for c in range(n)]),
        old_logprobs=torch.zeros(len(sample)),
        old_values=None,
        advantages=torch.linspace(-0.4, 0.5, len(sample)),
        returns=None,
        uids=[str(i) for i in range(len(lengths))],
    )


def _schedule(lengths, *, ranks=2, epochs=1, micro=64, seed=0, home=None, **options):
    """Check coverage, ownership and micro-batch bounds on the integer plan."""
    if home is None:
        home = torch.arange(len(lengths)) * ranks // len(lengths)
    owners, schedule = build_dp_schedule(
        torch.tensor(lengths),
        update_epochs=epochs,
        world_size=ranks,
        micro_batch_rows=micro,
        seed=seed,
        home=home,
        **options,
    )
    size, remainder = divmod(len(schedule), epochs)
    assert size and not remainder
    for start in range(0, len(schedule), size):
        seen = []
        for step in schedule[start : start + size]:
            assert len(step.parts) == ranks
            loads = []
            for rank, part in enumerate(step.parts):
                assert part and all(owners[b] == rank for b in part)
                loads.append(sum(lengths[b] for b in part))
                seen.extend(part)
            assert step.micro_batches == ceil(max(loads) / micro)
            assert step.micro_batches <= min(loads)
        assert sorted(seen) == list(range(len(lengths)))
    return [[set(part) for part in step.parts] for step in schedule]


def test_all_four_branch_length_combinations_keep_every_rank_busy():
    for lengths in product(range(1, 5), repeat=4):
        steps = _schedule(lengths, branches_per_step=2, micro=4)
        assert len(steps) == 2
        assert all(len(part) == 1 for step in steps for part in step), lengths


@pytest.mark.parametrize("sizing", [{"branches_per_step": 2}, {"rows_per_step": 3}])
def test_balancing_total_rows_cannot_empty_the_last_step(sizing):
    steps = _schedule([2, 2, 1, 1, 1, 1], **sizing)
    assert len(steps) == 3
    assert all(len(part) == 1 for step in steps for part in step)


def test_extra_branches_rotate_across_ranks():
    steps = _schedule([1] * 6, branches_per_step=3)
    assert [[len(part) for part in step] for step in steps] == [[2, 1], [1, 2]]


@pytest.mark.parametrize("rows", [None, 64])
def test_filtered_tail_keeps_all_branches_and_global_step_sizes(rows):
    steps = _schedule([1] * 31, branches_per_step=8, rows_per_step=rows)
    assert [sum(map(len, step)) for step in steps] == [8, 8, 8, 7]


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_pairing_equal_length_branches_aligns_micro_batches(seed):
    steps = _schedule([5, 1, 5, 1], branches_per_step=2, micro=2, epochs=3, seed=seed)
    for a, b in steps:
        assert (a, b) in [({0}, {2}), ({1}, {3})]


def test_incompatible_homes_are_repaired_before_the_first_epoch():
    steps = _schedule([2, 2, 1, 1], branches_per_step=2, micro=1, epochs=3)
    for a, b in steps:
        assert a | b in [{0, 1}, {2, 3}]
    assert len({i for a, _ in steps for i in a}) == 2


@pytest.mark.parametrize(
    ("home", "cross_node"),
    [([0, 0, 0, 0, 2, 2, 2, 2], 0), ([0, 0, 0, 1, 1, 1, 2, 2], 2)],
)
def test_only_a_node_short_of_branches_needs_remote_inputs(home, cross_node):
    nodes = [("a", "a")] * 2 + [("b", "b")] * 2
    steps = _schedule(
        [1] * 8,
        ranks=4,
        branches_per_step=4,
        trainer_nodes=nodes,
        home=torch.tensor(home),
    )
    remote = sum(
        nodes[home[i]] != nodes[rank]
        for step in steps
        for rank, part in enumerate(step)
        for i in part
    )
    assert remote == cross_node


def test_full_policy_pool_balances_rows_locally_on_each_node():
    lengths = [2] * 6 + [2, 2, 1, 1, 1, 1] + [2, 1, 1, 1, 1, 1] + [2] * 5 + [1]
    nodes = [("a", "a")] * 2 + [("b", "b")] * 2
    steps = _schedule(lengths, ranks=4, branches_per_step=12, trainer_nodes=nodes)
    # Loads start at 12, 8, 7 and 11. Each node can fix its own imbalance.
    totals = [0] * 4
    for step in steps:
        for rank, part in enumerate(step):
            assert all(nodes[b // 6] == nodes[rank] for b in part)
            totals[rank] += sum(lengths[b] for b in part)
    assert totals == [10, 10, 9, 9]


def test_toy_keeps_all_rows_at_home():
    steps = _schedule([2] * 64, ranks=8, rows_per_step=64, epochs=4)
    assert len(steps) == 8
    for step in steps:
        for rank, part in enumerate(step):
            assert len(part) == 4
            assert all(i // 8 == rank for i in part)


def test_mix_of_short_and_long_branches_balances_each_optimizer_step():
    lengths = [1, 1, 1, 1, 2, 2, 2, 2] * 8
    steps = _schedule(lengths, ranks=8, rows_per_step=64, epochs=4, seed=42)
    assert len(steps) == 8
    for step in steps:
        for rank, part in enumerate(step):
            assert all(i // 8 == rank for i in part)
            assert sum(lengths[i] for i in part) == 6
    assert steps[0] != steps[2]


def test_longest_remaining_branches_go_to_the_lightest_steps():
    lengths = [4, 3, 2, 1] * 2
    steps = _schedule(lengths, branches_per_step=4, micro=3, epochs=3)
    for step in steps:
        assert [sum(lengths[i] for i in part) for part in step] == [5, 5]


def test_repartition_offsets_long_branches_across_multiple_groups():
    # Keeping all homes would pack six rows on one rank and four on the other.
    steps = _schedule(
        [4, 3, 2, 1], branches_per_step=4, micro=1, home=torch.tensor([0, 1, 0, 1])
    )
    assert steps == [[{0, 3}, {1, 2}]]


def test_too_few_branches_for_every_rank_and_step():
    with pytest.raises(ValueError, match="4 branches"):
        _schedule([1] * 3, branches_per_step=2)


def test_incompatible_micro_batch_limit_reports_the_step_loads():
    with pytest.raises(ValueError, match=r"\[5, 1\]|\[1, 5\]"):
        _schedule([5, 1], branches_per_step=2, micro=2)


def _penalized(cfg, batch, outputs, reduce):
    log_ratio = outputs["logprobs"] - batch["old_logprobs"]
    penalty = reduce(log_ratio.square())
    policy = reduce(-log_ratio.exp() * batch["advantages"])
    return policy + cfg["beta"] * penalty, {"log_ratio_sq": penalty}


@pytest.mark.parametrize("value_chunks", [None, "first", "every"])
@pytest.mark.parametrize("reduction", ["branch_mean", "chunk_mean"])
@pytest.mark.parametrize("custom", [False, True])
def test_balanced_micro_batches_match_the_whole_step_loss_and_gradient(
    value_chunks, reduction, custom
):
    # The long branches (5 and 3 rows) require three aligned micro-batches.
    rows = _rows([5, 1, 3, 1])
    critic = value_chunks is not None
    if critic:
        rows.old_values = torch.zeros(len(rows))
        rows.returns = torch.full((len(rows),), 0.5)
        rows.value_valid = (
            rows.chunk == 0 if value_chunks == "first" else rows.chunk >= 0
        )
    plans = rank_plans(
        rows,
        branches_per_step=2,
        world_size=2,
        update_epochs=1,
        micro_batch_rows=2,
        reduction=reduction,
        seed=0,
        home=torch.tensor([0, 0, 1, 1]),
    )
    index = {key: torch.tensor(i) for i, key in enumerate(rows.keys(range(len(rows))))}
    batches = [
        plan.micro_batches([{"row": index[key]} for key in plan.keys]) for plan in plans
    ]
    beta = 0.02 if custom else 0.0
    objective = loss_config(
        critic=critic,
        huber_delta=1.0,
        policy_loss_fn=f"{__name__}:_penalized" if custom else None,
        beta=beta,
    ).build()
    # Stay inside the clipping limits so the reference has a simple closed form.
    x = torch.linspace(-0.1, 0.1, len(rows) * 2).reshape(-1, 2).requires_grad_()
    for step in zip(*batches, strict=True):
        losses, indices, penalties = [], [], []
        for rank in step:
            for batch in rank:
                i = batch.policy_inputs["row"]
                output = RowOutputs(x[i, 0], x[i, 1] if critic else None)
                loss, metrics = objective.micro_batch_loss(output, batch)
                losses.append(loss)
                if custom:
                    penalties.append(metrics["train/custom/log_ratio_sq"])
                indices.append(i)
        actual = sum(losses)
        i = torch.cat(indices)
        penalty = x[i, 0].square()
        policy = -x[i, 0].exp() * rows.advantages[i] + beta * penalty

        def mean(terms, indices):
            if reduction == "chunk_mean":
                return terms.mean()
            sample = rows.sample[indices]
            return torch.stack(
                [terms[sample == sid].mean() for sid in sample.unique()]
            ).mean()

        expected = mean(policy, i)
        if critic:
            learns = i[rows.value_valid[i]]
            expected = expected + mean(0.5 * (x[learns, 1] - 0.5).square(), learns)
        if custom:
            torch.testing.assert_close(sum(penalties), mean(penalty, i))
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual, x), torch.autograd.grad(expected, x)
        )
