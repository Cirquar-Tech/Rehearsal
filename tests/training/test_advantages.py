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

from rehearsal.rollout.sample import ChunkStep, Sample
from rehearsal.training.advantages import compute_advantages, groups_of, grpo
from rehearsal.training.batch import collate, row_weights


def test_gae_bootstraps_a_cut_branch_and_blocks_ended_ones():
    def step(reward, value, *, terminated=False, truncated=False):
        return ChunkStep(
            policy_inputs={},
            actions=torch.zeros(1),
            logprob=torch.tensor(0.0),
            value=torch.tensor(value),
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            policy_version=0,
        )

    samples = [
        Sample(
            "cut",
            (0,),
            0,
            0,
            [step(0.0, 0.5), step(0.0, 0.5)],
            "robodojo",
            torch.tensor(2.0),
        ),
        Sample("done", (1,), 0, 0, [step(1.0, 0.5, terminated=True)], "robodojo"),
        Sample(
            "timeout",
            (2,),
            0,
            0,
            [step(0.0, 0.5, truncated=True)],
            "robodojo",
            torch.tensor(0.5),
        ),
    ]
    cfg = algorithm_config("gae", gamma=0.5, gae_lambda=1.0, normalize_advantages=False)
    out = compute_advantages(samples, cfg, critic=True)
    # Cut: last = 0.5 * 2.0 - 0.5 = 0.5; first = (0.5 * 0.5 - 0.5) + 0.5 * 0.5 = 0.
    torch.testing.assert_close(out.advantages[0], torch.tensor([0.0, 0.5]))
    # Terminated and truncated (no bootstrap through truncation by default).
    torch.testing.assert_close(out.advantages[1:, 0], torch.tensor([0.5, -0.5]))
    # Statistics over the four chunks, before whitening.
    assert out.metrics["rollout/advantage/advantage_mean"] == pytest.approx(0.125)
    assert out.metrics["rollout/advantage/return_mean"] == pytest.approx(0.625)
    assert out.metrics["rollout/advantage/return_std"] == pytest.approx(
        out.metrics["rollout/advantage/advantage_std"]
    )
    assert out.metrics["rollout/advantage/advantage_std"] == pytest.approx(
        0.171875**0.5
    )
    assert out.metrics["rollout/advantage/value_mean"] == pytest.approx(0.5)
    assert out.metrics["rollout/advantage/value_std"] == 0.0
    # Only the cut branch bootstraps.
    assert out.metrics["rollout/advantage/bootstrap_value_mean"] == pytest.approx(2.0)
    bootstrapped = compute_advantages(
        samples,
        {**cfg, "bootstrap_on_truncation": True},
        critic=True,
    )
    torch.testing.assert_close(bootstrapped.advantages[2, 0], torch.tensor(-0.25))
    # The truncated branch bootstraps too.
    assert bootstrapped.metrics[
        "rollout/advantage/bootstrap_value_mean"
    ] == pytest.approx(1.25)


def test_reward_filter_drops_whole_groups_outside_the_bounds():
    batch = synthetic_batch(branches=16, grpo=True, seed=1)
    samples = samples_from_batch(batch)
    scores = [sum(s.score for s in samples[i : i + 4]) / 4 for i in range(0, 16, 4)]
    lower = sorted(scores)[1]
    cfg = algorithm_config(
        "grpo",
        filter_rewards=True,
        rewards_lower_bound=lower,
        rewards_upper_bound=10.0,
    )
    out = compute_advantages(samples, cfg, critic=False)
    assert len(out.samples) == 4 * sum(score >= lower for score in scores)
    assert out.metrics["rollout/filter/kept_branch_fraction"] == len(out.samples) / 16


def _branch(group, member, rewards, *, valid=True):
    """A branch of one-element chunks; ``valid=False`` marks its last chunk's
    reward-model verdict invalid."""
    steps = [
        ChunkStep(
            policy_inputs={},
            actions=torch.zeros(1),
            logprob=torch.tensor(0.0),
            value=torch.tensor(0.0),
            reward=float(reward),
            terminated=index == len(rewards) - 1,
            truncated=False,
            policy_version=0,
            reward_valid=valid or index < len(rewards) - 1,
        )
        for index, reward in enumerate(rewards)
    ]
    return Sample(f"{group}-{member}", (group,), member, 0, steps, "robodojo")


def test_a_branch_with_an_invalid_reward_is_ignored():
    samples = [
        _branch(0, 0, [0.0, 1.0]),
        _branch(1, 0, [0.0, 0.0], valid=False),
        _branch(2, 0, [0.0, 0.2]),
    ]
    out = compute_advantages(
        samples, algorithm_config("gae", normalize_advantages=False), critic=True
    )
    assert [sample.uid for sample in out.samples] == ["0-0", "2-0"]
    assert "rollout/filter/invalid_reward_groups" not in out.metrics


@pytest.mark.parametrize("estimator", ["gae", "sequence_advantage"])
@pytest.mark.parametrize("scope", ["global", "task"])
def test_single_valid_chunk_is_centered_without_changing_its_return(estimator, scope):
    samples = [_branch(0, 0, [1.0]), _branch(1, 0, [0.0], valid=False)]
    out = compute_advantages(
        samples,
        algorithm_config(estimator, advantage_normalize_scope=scope),
        critic=True,
    )
    assert out.advantages.item() == 0.0
    assert out.returns.item() == 1.0
    assert out.value_valid.item()


def test_grpo_normalizes_over_the_valid_members_and_drops_lone_ones():
    scores = [1.0, 2.0, 3.0, 9.0]
    kept_group = [_branch(0, m, [s], valid=m != 3) for m, s in enumerate(scores)]
    lone_group = [_branch(1, m, [s], valid=m == 0) for m, s in enumerate(scores)]
    whole_group = [_branch(2, m, [s]) for m, s in enumerate(scores)]
    out = compute_advantages(
        kept_group + lone_group + whole_group, algorithm_config("grpo"), critic=False
    )
    assert [sample.uid for sample in out.samples] == [
        "0-0",
        "0-1",
        "0-2",
        *(f"2-{m}" for m in range(4)),
    ]
    # Group 0's baseline is its three valid members, not the invalid fourth.
    group0 = out.advantages[:3, 0]
    torch.testing.assert_close(group0, (torch.tensor([1.0, 2.0, 3.0]) - 2.0) / 1.0)
    assert out.metrics["rollout/filter/invalid_reward_groups"] == 1


def _grpo_with_targets(cfg, data):
    data["extra"]["reward"] = data["rewards"][..., None]
    data["returns"] = data["rewards"]
    grpo(cfg, data)


def test_grpo_drops_lone_branches_before_whitening_and_weighting():
    samples = [
        _branch(0, 0, [1, 2]),
        _branch(1, 0, [99, 90, 90]),
        _branch(0, 1, [1]),
        _branch(1, 1, [2], valid=False),
        _branch(2, 0, [3], valid=False),
    ]
    cfg = algorithm_config(
        "grpo",
        normalize_advantages=True,
        value_chunks="first",
        advantage_fn=f"{__name__}:_grpo_with_targets",
    )
    out = compute_advantages(samples, cfg, critic=True)
    assert out.metrics["rollout/filter/invalid_reward_groups"] == 2
    assert out.metrics["train/groups"] == 1
    assert out.valid.tolist() == [[True, True], [True, False]]
    assert out.advantages[out.valid].mean().item() == pytest.approx(0, abs=1e-6)
    rows = collate(out, ("robodojo",))
    assert rows.uids == ["0-0", "0-1"]
    assert rows.returns.tolist() == [1, 2, 1]
    assert rows.value_valid.tolist() == [True, False, True]
    assert rows.extra["reward"].flatten().tolist() == [1, 2, 1]
    weights = row_weights(rows, torch.arange(len(rows)), "branch_mean")
    assert weights.tolist() == [0.25, 0.25, 0.5]


def test_an_update_of_invalid_rewards_only_fails():
    samples = [_branch(0, 0, [1.0], valid=False)]
    with pytest.raises(ValueError, match="invalid reward"):
        compute_advantages(
            samples, algorithm_config("gae", normalize_advantages=False), critic=True
        )


def _rloo(cfg, data):
    assert isinstance(cfg, dict)
    assert data["bootstrap"] is data["values"] is None
    scores = data["rewards"].sum(dim=1)
    adv = torch.zeros_like(scores)
    for ids in groups_of(data["samples"]):
        group = scores[ids]
        if len(ids) == 1:
            adv[ids] = group
        else:
            adv[ids] = group - (group.sum() - group) / (len(ids) - 1)
    data["advantages"] = adv[:, None] * data["valid"] * cfg["scale"]
    data["metrics"]["rollout/advantage/score_sum"] = scores.sum()
    data["extra"]["marker"] = torch.stack([data["rewards"], data["valid"]], dim=-1)
    data["scratch"] = scores


def test_custom_estimator_decides_how_to_handle_partial_groups():
    samples = [
        _branch(0, 2, [1.0, 2.0]),
        _branch(1, 3, [2.0, 4.0]),
        _branch(0, 1, [99], valid=False),
        _branch(0, 0, [1.0]),
        _branch(2, 0, [10.0]),
        _branch(1, 0, [2.0]),
        _branch(0, 3, [5.0]),
    ]
    cfg = algorithm_config("grpo", advantage_fn=f"{__name__}:_rloo", scale=2.0)
    out = compute_advantages(samples, cfg, critic=False)
    assert out.advantages.tolist() == [
        [0, 0],
        [8, 8],
        [-6, 0],
        [20, 0],
        [-8, 0],
        [6, 0],
    ]
    assert out.returns is out.value_valid is None
    assert out.metrics == {"rollout/advantage/score_sum": 27.0}
    assert isinstance(out.metrics["rollout/advantage/score_sum"], float)
    assert set(out.extra) == {"marker"}
    assert out.extra["marker"].shape == (6, 2, 2)
    assert torch.equal(out.extra["marker"][..., 1], out.valid)


def test_single_branch_custom_estimator_receives_the_raw_reward():
    cfg = algorithm_config(
        "grpo", group_size=1, advantage_fn=f"{__name__}:_rloo", scale=1
    )
    samples = [_branch(0, 0, [1, 2])]
    out = compute_advantages(samples, cfg, critic=False)
    assert out.advantages.tolist() == [[3, 3]]
    with pytest.raises(ValueError, match="GRPO.*two valid"):
        compute_advantages(samples, algorithm_config("grpo"), critic=False)


def _discounted(cfg, data):
    rewards = data["rewards"]
    time = torch.arange(rewards.shape[1], dtype=rewards.dtype)
    scores = (rewards * data["valid"] * cfg["gamma"] ** time).sum(dim=1)
    centered = torch.empty_like(scores)
    for rows in groups_of(data["samples"]):
        group = scores[rows]
        centered[rows] = group - group.mean()
    data["advantages"] = centered[:, None] * data["valid"]


@pytest.mark.parametrize("scope", [None, "global", "task"])
def test_discounted_groups_use_the_selected_reward_filter_and_whitening(scope):
    samples = [
        _branch(0, 0, [1, 2]),
        _branch(0, 1, [4]),
        _branch(1, 0, [0, 6]),
        _branch(1, 1, [7]),
        _branch(2, 0, [5]),
        _branch(2, 1, [99], valid=False),
        _branch(3, 0, [6]),
        _branch(3, 1, [10]),
    ]
    for sample in samples[2:]:
        sample.task_id = 1
    cfg = algorithm_config(
        "grpo",
        advantage_fn=f"{__name__}:_discounted",
        gamma=0.5,
        filter_rewards=True,
        rewards_upper_bound=7.0,
        normalize_advantages=scope is not None,
        advantage_normalize_scope=scope,
    )
    out = compute_advantages(samples, cfg, critic=False)
    assert out.samples == samples[:5]
    assert out.metrics["rollout/filter/kept_branch_fraction"] == 5 / 8
    # Group scores [2, 4], [3, 7] and [5] after discounting.
    expected = torch.tensor([-1, -1, 1, -2, -2, 2, 0], dtype=torch.float64)
    if scope is not None:
        chunks = (expected[:3], expected[3:]) if scope == "task" else (expected,)
        expected = torch.cat([(x - x.mean()) / (x.std() + 1e-5) for x in chunks])
    torch.testing.assert_close(out.advantages[out.valid], expected.float())
    assert not out.advantages[~out.valid].any()


def _reward_advantages(cfg, data):
    assert data["values"].shape == data["valid"].shape
    assert (data["bootstrap"] is not None) == cfg["bootstrap"]
    data["advantages"] = data["returns"] = data["rewards"].long()


@pytest.mark.parametrize("name", ["gae", "sequence_advantage"])
def test_custom_ppo_keeps_task_whitening_and_value_supervision(name):
    samples = [_branch(0, 0, [1.0, 3.0]), _branch(1, 0, [7.0])]
    samples[1].task_id = 1
    cfg = algorithm_config(
        name,
        gamma=1.0,
        advantage_fn=f"{__name__}:_reward_advantages",
        advantage_normalize_scope="task",
    )
    out = compute_advantages(samples, cfg, critic=True)
    assert out.returns.tolist() == [[1, 3], [7, 0]]
    assert out.value_valid.tolist() == [[True, name == "gae"], [True, False]]
    scale = 1 / (2**0.5 + 1e-5)
    torch.testing.assert_close(out.advantages, torch.tensor([[-scale, scale], [0, 0]]))


def test_multiple_branches_can_learn_values_without_bootstrapping():
    cfg = algorithm_config(
        "gae",
        group_size=2,
        advantage_fn=f"{__name__}:_reward_advantages",
        bootstrap=False,
        value_chunks="first",
        normalize_advantages=False,
    )
    samples = [_branch(0, 0, [1, 2]), _branch(0, 1, [4])]
    out = compute_advantages(samples, cfg, critic=True)
    assert out.returns.tolist() == [[1, 2], [4, 0]]
    assert out.value_valid.tolist() == [[True, False], [True, False]]


@pytest.mark.parametrize("name", ["gae", "sequence_advantage"])
def test_value_estimators_explain_missing_inputs(name):
    sample = _branch(0, 0, [1])
    cfg = algorithm_config(name)
    with pytest.raises(ValueError, match="critic values"):
        compute_advantages([sample], cfg, critic=False)
    sample.steps[0].value = None
    with pytest.raises(ValueError, match="critic value.*0-0"):
        compute_advantages([sample], cfg, critic=True)


def test_gae_requires_the_bootstrap_of_a_cut_branch():
    sample = _branch(0, 0, [1])
    sample.steps[0].terminated = False
    with pytest.raises(ValueError, match="bootstrap value.*0-0"):
        compute_advantages([sample], algorithm_config("gae"), critic=True)
    with pytest.raises(ValueError, match="algorithm.bootstrap"):
        compute_advantages(
            [sample], algorithm_config("gae", bootstrap=False), critic=True
        )


def _bad_targets(cfg, data):
    data["advantages"] = data["returns"] = data["rewards"]
    tensor = data["rewards"]
    if cfg["error"] == "device":
        tensor = tensor.to("meta")
    else:
        tensor = tensor.squeeze(1)
    if cfg["invalid"] == "extra":
        data["extra"]["confidence"] = tensor
    else:
        data[cfg["invalid"]] = tensor


@pytest.mark.parametrize("invalid", ["advantages", "returns", "extra"])
@pytest.mark.parametrize("error", ["shape", "device"])
def test_bad_advantage_tensor_names_the_path_and_field(invalid, error):
    cfg = algorithm_config(
        "gae", advantage_fn=f"{__name__}:_bad_targets", invalid=invalid, error=error
    )
    with pytest.raises(ValueError, match=rf"_bad_targets.*{invalid}"):
        compute_advantages([_branch(0, 0, [1.0])], cfg, critic=True)


def test_a_ppo_advantage_function_must_write_returns():
    cfg = algorithm_config("gae", advantage_fn="_fakes.algorithm:constant")
    with pytest.raises(ValueError, match="constant.*returns"):
        compute_advantages([_branch(0, 0, [1.0])], cfg, critic=True)


def _failed_advantage(cfg, data):
    raise RuntimeError("failed to compute advantages")


def test_advantage_function_errors_propagate():
    cfg = algorithm_config("gae", advantage_fn=f"{__name__}:_failed_advantage")
    with pytest.raises(RuntimeError, match="failed to compute advantages"):
        compute_advantages([_branch(0, 0, [1.0])], cfg, critic=True)


def _learned_targets(cfg, data):
    scale = torch.tensor(2.0, requires_grad=True)
    score = data["rewards"] * scale
    data["advantages"] = score
    data["returns"] = score + 1
    data["extra"]["confidence"] = score.sigmoid()


def test_training_targets_leave_the_driver_without_an_autograd_graph():
    out = compute_advantages(
        [_branch(0, 0, [1, 2])],
        algorithm_config("gae", advantage_fn=f"{__name__}:_learned_targets"),
        critic=True,
    )
    for target in (out.advantages, out.returns, out.extra["confidence"]):
        assert not target.requires_grad
