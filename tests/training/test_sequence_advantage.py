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

"""PPO with a shared sequence advantage and a single initial value target."""

import pytest
import torch
from _fakes.algorithm import loss_config
from _fakes.recipe import algorithm_config

from rehearsal.core.policy import RowOutputs
from rehearsal.rollout.sample import ChunkStep, Sample
from rehearsal.training.advantages import compute_advantages
from rehearsal.training.batch import collate, rank_plans
from rehearsal.training.objective import MicroBatch


def _step(reward, value, *, terminated=False):
    return ChunkStep(
        policy_inputs={},
        actions=torch.zeros(1),
        logprob=torch.tensor(-1.0),
        value=torch.tensor(value),
        reward=reward,
        terminated=terminated,
        truncated=False,
        policy_version=0,
    )


def _samples(bootstrap=None):
    # Window rewards land on the last chunk. The rollout asks the critic for no
    # bootstrap value under sequence_advantage, so cut branches carry None.
    value = None if bootstrap is None else torch.tensor(bootstrap)
    return [
        Sample("a", (0,), 0, 0, [_step(0.0, 0.3), _step(1.0, 0.9)], "robodojo", value),
        Sample("b", (1,), 0, 0, [_step(0.0, 0.6), _step(0.2, 0.1)], "robodojo", value),
        Sample("c", (2,), 0, 0, [_step(0.5, 0.5, terminated=True)], "robodojo"),
        Sample("d", (3,), 0, 0, [_step(0.0, 0.2), _step(0.0, 0.7)], "robodojo", value),
    ]


def test_every_valid_chunk_gets_the_sequence_return_minus_the_initial_value():
    out = compute_advantages(
        _samples(),
        algorithm_config("sequence_advantage", normalize_advantages=False),
        critic=True,
    )
    expected = torch.tensor(
        [[0.7, 0.7], [-0.4, -0.4], [0.0, 0.0], [-0.2, -0.2]], dtype=torch.float32
    )
    expected[2, 0] = 0.0  # c: reward 0.5 - V(O0) 0.5; its second chunk is padding
    torch.testing.assert_close(out.advantages, expected)
    torch.testing.assert_close(
        out.returns,
        torch.tensor([[1.0, 0.0], [0.2, 0.0], [0.5, 0.0], [0.0, 0.0]]),
    )
    assert out.value_valid.tolist() == [[True, False]] * 4
    assert out.metrics["rollout/advantage/sequence_reward_mean"] == pytest.approx(0.425)
    assert out.metrics["rollout/advantage/initial_value_mean"] == pytest.approx(0.4)
    assert out.metrics["rollout/advantage/initial_value_abs_error"] == pytest.approx(
        0.325
    )


def test_sequence_supervision_can_target_every_chunk():
    cfg = algorithm_config("sequence_advantage", value_chunks="every")
    out = compute_advantages(_samples(), cfg, critic=True)
    torch.testing.assert_close(
        out.returns, torch.tensor([[1, 1], [0.2, 0.2], [0.5, 0.0], [0, 0]])
    )
    assert torch.equal(out.value_valid, out.valid)


def test_whitening_and_the_recipe_settings_apply():
    out = compute_advantages(
        _samples(), algorithm_config("sequence_advantage"), critic=True
    )
    valid = out.advantages[out.valid]
    assert float(valid.mean()) == pytest.approx(0.0, abs=1e-6)
    assert float(valid.std()) == pytest.approx(1.0, abs=1e-4)


def test_gae_values_still_learn_on_every_chunk():
    out = compute_advantages(
        _samples(5.0),
        algorithm_config("gae", gamma=1.0, gae_lambda=1.0, normalize_advantages=False),
        critic=True,
    )
    assert torch.equal(out.value_valid, out.valid)


def _plans(algorithm, *, reduction="chunk_mean", world_size=2, micro=4):
    samples = _samples(5.0 if algorithm == "gae" else None)
    rows = collate(
        compute_advantages(
            samples, algorithm_config(algorithm, gamma=1.0), critic=True
        ),
        ("robodojo",),
    )
    return rows, rank_plans(
        rows,
        branches_per_step=rows.branches,
        update_epochs=1,
        world_size=world_size,
        micro_batch_rows=micro,
        reduction=reduction,
        seed=3,
    )


@pytest.mark.parametrize("reduction", ["branch_mean", "chunk_mean"])
def test_only_first_chunks_carry_value_weight_and_it_sums_to_one(reduction):
    rows, plans = _plans("sequence_advantage", reduction=reduction)
    assert rows.value_valid.tolist() == [True, False, True, False, True, True, False]
    learns, weights = [], []
    for plan in plans:
        for micro in plan.steps[0]:
            for row, weight in zip(micro.rows.tolist(), micro.value_weights.tolist()):
                learns.append(plan.keys[row][1] == 0)
                weights.append(weight)
    assert all((weight > 0) == first for weight, first in zip(weights, learns))
    assert sum(weights) == pytest.approx(1.0)
    assert all(w == pytest.approx(0.25) for w in weights if w > 0)


def test_gae_value_weights_are_the_row_weights():
    _, plans = _plans("gae")
    for plan in plans:
        for micro in plan.steps[0]:
            assert torch.equal(micro.value_weights, micro.weights)


def _outputs(values):
    return RowOutputs(
        logprobs=torch.full((len(values),), -1.0),
        values=torch.tensor(values),
        value_logits=None,
        value_support=None,
    )


def test_a_row_whose_value_does_not_learn_adds_no_value_loss():
    objective = loss_config(critic=True, value_clip=10.0).build()

    def loss(returns, value_weights):
        batch = MicroBatch(
            policy_inputs={},
            embodiments=("robodojo",),
            embodiment=torch.zeros(2, dtype=torch.long),
            old_logprobs=torch.full((2,), -1.0),
            advantages=torch.zeros(2),
            weights=torch.tensor([0.5, 0.5]),
            value_weights=torch.tensor(value_weights),
            returns=torch.tensor(returns),
            old_values=torch.tensor([0.4, 0.4]),
        )
        return objective.micro_batch_loss(_outputs([0.4, 0.4]), batch)

    first, sums = loss([1.0, 0.0], [1.0, 0.0])
    second, _ = loss([1.0, 123.0], [1.0, 0.0])
    torch.testing.assert_close(first, second)
    # Huber with a large delta: 0.5 * (1.0 - 0.4) ** 2 on the learning row only.
    torch.testing.assert_close(first, torch.tensor(0.18))
    assert float(sums["train/_value_count"]) == 1.0
    assert float(sums["train/_value_returns_sum"]) == pytest.approx(1.0)
