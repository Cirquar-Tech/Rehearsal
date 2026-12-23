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

import pytest
import torch
from _fakes.recipe import algorithm_config
from old_layout import samples_from_batch, synthetic_batch

from rehearsal.training.advantages import compute_advantages
from rehearsal.training.batch import (
    collate,
    rank_plans,
    row_weights,
    sample_inputs,
    stack_inputs,
)
from rehearsal.training.dp_schedule import assign_branches, steps_per_epoch
from rehearsal.training.losses import (
    distributional_value_terms,
    policy_terms,
    weighted_sum,
)
from rehearsal.training.objective import finish_metrics


def _rows(batch, *, critic):
    samples = samples_from_batch(batch)
    cfg = algorithm_config("gae" if critic else "grpo")
    return collate(compute_advantages(samples, cfg, critic=critic), ("robodojo",))


def _index(rows):
    """Each row's position in ``rows``, by key."""
    return {key: i for i, key in enumerate(rows.keys(range(len(rows))))}


def _step_rows(rows, plans, step):
    """Each rank's rows of one step, as indices into ``rows``."""
    index = _index(rows)
    return [
        [index[plan.keys[r]] for micro in plan.steps[step] for r in micro.rows.tolist()]
        for plan in plans
    ]


def _step_weights(plans, step):
    return torch.cat([micro.weights for plan in plans for micro in plan.steps[step]])


def test_two_hot_interpolates_between_adjacent_increasing_support_points():
    support = torch.tensor([0.0, 0.25, 1.0])
    logits = torch.tensor([[1.0, 0.0, -1.0], [-1.0, 0.0, 1.0]], requires_grad=True)
    returns = torch.tensor([0.125, 0.4375])
    values = logits.softmax(-1) @ support
    terms = distributional_value_terms(logits, support, returns, values)
    targets = torch.tensor([[0.5, 0.5, 0.0], [0.0, 0.75, 0.25]])
    expected = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    torch.testing.assert_close(terms.loss, expected)
    terms.loss.sum().backward()
    torch.testing.assert_close(logits.grad, logits.softmax(-1) - targets)


def test_collate_keeps_only_valid_chunks_in_branch_order():
    batch = synthetic_batch(branches=32, grpo=False, seed=5)
    samples = samples_from_batch(batch)
    rows = collate(
        compute_advantages(samples, algorithm_config("gae"), critic=True), ("robodojo",)
    )
    valid = batch["loss_mask"][..., 0]
    assert len(rows) == int(valid.sum())
    assert rows.embodiments == ("robodojo",)
    assert torch.equal(rows.embodiment, torch.zeros_like(rows.sample))
    expected = [(b, c) for b in range(32) for c in range(2) if valid[c, b]]
    assert list(zip(rows.sample.tolist(), rows.chunk.tolist())) == expected
    torch.testing.assert_close(
        rows.old_logprobs, batch["prev_logprobs"].sum(dim=(2, 3)).T[valid.T]
    )
    assert rows.uids == [sample.uid for sample in samples]
    inputs = stack_inputs(sample_inputs(samples, rows.keys([0, 1])))
    assert inputs["row"].shape == (2, 2)


def test_extra_follows_the_policy_inputs_across_ranks_steps_and_epochs():
    samples = samples_from_batch(
        synthetic_batch(branches=16, grpo=True, seed=8, horizon=4)
    )
    adv = compute_advantages(samples, algorithm_config("grpo"), critic=False)
    n, k = adv.valid.shape
    marker = torch.stack(
        torch.meshgrid(torch.arange(n), torch.arange(k), indexing="ij"), dim=-1
    )
    adv.extra["row"] = marker
    rows = collate(adv, ("robodojo",))
    plans = rank_plans(
        rows,
        branches_per_step=4,
        update_epochs=2,
        world_size=2,
        micro_batch_rows=3,
        reduction="branch_mean",
        seed=4,
    )
    seen = 0
    for plan in plans:
        for step in plan.micro_batches(sample_inputs(samples, plan.keys)):
            for micro in step:
                batch = micro.to(torch.device("cpu"))
                assert torch.equal(batch.extra["row"], batch.policy_inputs["row"])
                seen += len(batch.extra["row"])
    assert seen == 2 * len(rows)


@pytest.mark.parametrize("reduction", ["chunk_mean", "branch_mean"])
def test_steps_keep_branches_whole_and_weights_sum_to_one(reduction):
    rows = _rows(synthetic_batch(branches=32, grpo=True, seed=6), critic=False)
    plans = rank_plans(
        rows,
        branches_per_step=8,
        update_epochs=1,
        world_size=2,
        micro_batch_rows=4,
        reduction=reduction,
        seed=0,
    )
    seen = []
    for step in range(4):
        per_rank = _step_rows(rows, plans, step)
        indices = torch.tensor([row for part in per_rank for row in part])
        seen.extend(indices.tolist())
        branches = rows.sample[indices].unique()
        # A branch's rows train in one step on one rank.
        assert torch.isin(rows.sample, branches).sum() == indices.numel()
        rank_branches = [set(rows.sample[part].tolist()) for part in per_rank]
        assert not rank_branches[0] & rank_branches[1]
        weights = _step_weights(plans, step)
        torch.testing.assert_close(weights.sum(), torch.tensor(1.0))
        if reduction == "branch_mean":
            # A branch's chunks share 1 / branches between them.
            per_branch = torch.zeros(32).index_add_(0, rows.sample[indices], weights)
            torch.testing.assert_close(
                per_branch[branches], torch.full((len(branches),), 1 / len(branches))
            )
    assert sorted(seen) == list(range(len(rows)))


def test_ignored_branches_keep_the_updates_step_count():
    """An update whose kept branches do not divide by branches_per_step (a
    branch with an invalid reward was ignored) keeps
    round(branches / branches_per_step) steps instead of failing."""
    assert steps_per_epoch(2047, 4094, 256, 1024) == 8
    assert steps_per_epoch(2048, 4096, 256, 1024) == 8
    assert steps_per_epoch(3, 6, 8, 64) == 1
    # Without branches_per_step, steps follow the rows.
    assert steps_per_epoch(32, 60, None, 16) == 4
    rows = _rows(synthetic_batch(branches=31, grpo=False, seed=6), critic=True)
    num_steps = steps_per_epoch(rows.branches, len(rows), 8, 64)
    assert num_steps == 4
    plans = rank_plans(
        rows,
        branches_per_step=8,
        update_epochs=1,
        world_size=2,
        micro_batch_rows=4,
        reduction="branch_mean",
        seed=0,
    )
    seen, counts = [], []
    for step in range(num_steps):
        per_rank = _step_rows(rows, plans, step)
        seen.extend(row for part in per_rank for row in part)
        counts.extend(len(set(rows.sample[part].tolist())) for part in per_rank)
        torch.testing.assert_close(_step_weights(plans, step).sum(), torch.tensor(1.0))
    assert sorted(seen) == list(range(len(rows)))
    assert sum(counts) == 31 and max(counts) - min(counts) <= 1


def test_update_epochs_reshuffle_the_steps_reproducibly():
    """Every epoch covers each chunk once, in another partition into steps
    (re-splitting an unchanged batch would hand every epoch the same
    minibatches); the same seed gives the same partitions."""
    rows = _rows(synthetic_batch(branches=32, grpo=True, seed=8), critic=False)

    def partitions(seed):
        plans = rank_plans(
            rows,
            branches_per_step=8,
            update_epochs=3,
            world_size=2,
            micro_batch_rows=4,
            reduction="branch_mean",
            seed=seed,
        )
        steps = [
            frozenset(row for part in _step_rows(rows, plans, step) for row in part)
            for step in range(12)
        ]
        return [frozenset(steps[i : i + 4]) for i in range(0, 12, 4)]

    epochs = partitions(seed=1)
    for epoch in epochs:
        assert set().union(*epoch) == set(range(len(rows)))
        assert sum(len(step) for step in epoch) == len(rows)
    assert len(set(epochs)) == 3
    assert partitions(seed=1) == epochs
    assert partitions(seed=2) != epochs


def test_each_rank_trains_its_own_rows_every_epoch_in_equal_micro_batches():
    rows = _rows(synthetic_batch(branches=64, grpo=False, seed=7), critic=True)
    plans = rank_plans(
        rows,
        branches_per_step=32,
        update_epochs=3,
        world_size=4,
        micro_batch_rows=8,
        reduction="chunk_mean",
        seed=3,
    )
    for step in range(6):
        assert len({len(plan.steps[step]) for plan in plans}) == 1
        assert all(
            0 < micro.rows.numel() <= 8 for plan in plans for micro in plan.steps[step]
        )
    for plan in plans:
        for epoch in range(3):
            micros = [m for step in plan.steps[2 * epoch : 2 * epoch + 2] for m in step]
            trained = [r for micro in micros for r in micro.rows.tolist()]
            assert sorted(trained) == list(range(len(plan.keys)))
    # The ranks' rows partition the update by whole branches, within one
    # branch of each other in size.
    keys = [set(plan.keys) for plan in plans]
    assert sum(map(len, keys)) == len(set().union(*keys)) == len(rows)
    uids = [{uid for uid, _ in plan.keys} for plan in plans]
    assert sum(map(len, uids)) == len(set().union(*uids))
    sizes = [len(plan.keys) for plan in plans]
    assert max(sizes) - min(sizes) <= 2


def test_branches_stay_home_unless_they_balance_the_ranks():
    lengths = torch.tensor([2, 1, 2, 2, 1, 1, 2, 1])
    home = torch.tensor([0, 0, 0, 0, 0, 0, 1, 1])
    owner = assign_branches(lengths, 2, home)
    assert [int(lengths[owner == rank].sum()) for rank in range(2)] == [6, 6]
    moved = owner != home
    # Only rank 0's surplus moves: the 3 rows that close the gap.
    assert not moved[6:].any() and int(lengths[moved].sum()) == 3
    balanced = torch.tensor([0, 0, 0, 1, 1, 1, 1, 0])
    assert torch.equal(assign_branches(lengths, 2, balanced), balanced)
    # Without homes the longest branches spread first.
    spread = assign_branches(lengths, 3)
    loads = [int(lengths[spread == rank].sum()) for rank in range(3)]
    assert max(loads) - min(loads) <= 2


def test_plans_and_micro_batches_follow_the_homes():
    batch = synthetic_batch(branches=16, grpo=False, seed=9)
    samples = samples_from_batch(batch)
    rows = collate(
        compute_advantages(samples, algorithm_config("gae"), critic=True), ("robodojo",)
    )
    home = torch.arange(16) % 2
    plans = rank_plans(
        rows,
        branches_per_step=rows.branches,
        update_epochs=1,
        world_size=2,
        micro_batch_rows=4,
        reduction="chunk_mean",
        seed=5,
        home=home,
    )
    uid_home = dict(zip(rows.uids, home.tolist(), strict=True))
    off_home = sum(
        uid_home[uid] != rank for rank, plan in enumerate(plans) for uid, _ in plan.keys
    )
    lengths = torch.bincount(rows.sample, minlength=16)
    gap = abs(int(lengths[home == 0].sum()) - int(lengths[home == 1].sum()))
    assert off_home <= gap
    # A micro-batch stacks its rows' inputs with their own scalars.
    index = _index(rows)
    for plan in plans:
        batches = plan.micro_batches(sample_inputs(samples, plan.keys))[0]
        for micro, batch in zip(plan.steps[0], batches, strict=True):
            keys = [plan.keys[r] for r in micro.rows.tolist()]
            expected = stack_inputs(sample_inputs(samples, keys))
            assert torch.equal(batch.policy_inputs["row"], expected["row"])
            global_rows = torch.tensor([index[key] for key in keys])
            assert torch.equal(batch.old_logprobs, rows.old_logprobs[global_rows])
            assert torch.equal(batch.advantages, rows.advantages[global_rows])


def test_step_loss_does_not_depend_on_the_split():
    batch = synthetic_batch(branches=64, grpo=True, seed=10)
    rows = _rows(batch, critic=False)
    weights = row_weights(rows, torch.arange(len(rows)), "branch_mean")
    logprobs = rows.old_logprobs + 0.05
    whole = weighted_sum(
        policy_terms(
            logprobs,
            rows.old_logprobs,
            rows.advantages,
            clip_ratio_low=0.2,
            clip_ratio_high=0.2,
        ).loss,
        weights,
    )
    index = _index(rows)
    for world_size, micro in ((1, 7), (4, 5), (8, 3)):
        plans = rank_plans(
            rows,
            branches_per_step=rows.branches,
            update_epochs=1,
            world_size=world_size,
            micro_batch_rows=micro,
            reduction="branch_mean",
            seed=4,
        )
        total = 0
        for plan in plans:
            for micro_plan in plan.steps[0]:
                local = micro_plan.rows
                mb = torch.tensor([index[plan.keys[r]] for r in local.tolist()])
                total = total + weighted_sum(
                    policy_terms(
                        logprobs[mb],
                        plan.old_logprobs[local],
                        plan.advantages[local],
                        clip_ratio_low=0.2,
                        clip_ratio_high=0.2,
                    ).loss,
                    micro_plan.weights,
                )
        torch.testing.assert_close(total, whole)


def test_value_means_come_from_the_reduced_sums():
    metrics = finish_metrics(
        {
            "train/_value_count": 4.0,
            "train/_value_returns_sum": 2.0,
            "train/_value_returns_sq_sum": 2.0,
            "train/_value_residual_sum": 0.4,
            "train/_value_residual_sq_sum": 0.5,
        }
    )
    assert metrics["train/value_target_mean"] == pytest.approx(0.5)
    assert metrics["train/value_mean"] == pytest.approx(0.4)
    assert metrics["train/value_explained_variance"] == pytest.approx(1 - 0.115 / 0.25)
    assert not any("/_" in key for key in metrics)
