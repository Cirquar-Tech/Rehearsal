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

"""Custom actor losses and their interaction with the built-in critic."""

from unittest.mock import Mock, patch

import pytest
import torch
from _fakes.algorithm import loss_config

from rehearsal.core.policy import RowOutputs
from rehearsal.policies.openpi.backend import OpenPIBackend
from rehearsal.training.objective import MicroBatch, PolicyGradient, finish_metrics


def _batch():
    return MicroBatch(
        policy_inputs={},
        old_logprobs=torch.zeros(2),
        advantages=torch.tensor([1.0, -1.0]),
        weights=torch.tensor([0.125, 0.25]),
        embodiments=("bajie", "realworld"),
        embodiment=torch.tensor([0, 1]),
        extra={"feature": torch.tensor([0.25, 0.75])},
    )


def _auxiliary(cfg, batch, outputs, reduce):
    assert set(outputs) == {"logprobs", "extra"}
    assert set(outputs["extra"]) == {"feature"}
    aux = reduce(batch["extra"]["feature"] * outputs["extra"]["feature"])
    return reduce(outputs["logprobs"]) + cfg["beta"] * aux, {"loss": aux}


@pytest.mark.parametrize("kind", ["actor_only", "scalar", "two_hot"])
def test_actor_extras_and_gradients_are_separate_from_the_critic(kind):
    critic = kind != "actor_only"
    algorithm = {"policy_loss_fn": f"{__name__}:_auxiliary", "beta": 2.0}
    if kind == "scalar":
        algorithm.update(value_clip=0.2, huber_delta=10.0)
    objective = PolicyGradient.settings(algorithm, critic=critic).build()
    batch = _batch()
    actor = torch.tensor([0.2, -0.3], requires_grad=True)
    feature = torch.tensor([1.0, 2.0], requires_grad=True)
    result = {"logprobs": actor[:, None], "feature": feature}
    if critic:
        batch.value_weights = torch.tensor([0.0, 0.5])
        batch.old_values = torch.full((2,), 0.5)
        batch.returns = torch.tensor([1.0, 0.75])
        if kind == "scalar":
            parameter = batch.old_values.clone().requires_grad_()
            result["values"] = parameter
            result["critic"] = {}
            expected_value = 0.5 * 0.25**2
            expected_grad = torch.tensor([0.0, -0.125])
        else:
            parameter = torch.zeros((2, 2), requires_grad=True)
            result["values"] = parameter.softmax(-1)[:, 1]
            result["critic"] = {
                "value_logits": parameter,
                "value_support": torch.tensor([0.0, 1.0]),
            }
            expected_value = torch.log(torch.tensor(2.0))
            expected_grad = torch.tensor([[0.0, 0.0], [0.125, -0.125]])
        result["critic"].update(logprobs=parameter, feature=parameter)
    model = Mock(return_value=result)
    with patch.object(objective, "policy_loss_fn", wraps=_auxiliary) as plugin:
        loss, sums = objective.loss(model, OpenPIBackend(), batch)
        plugin.assert_called_once()
    model.assert_called_once_with(
        forward_inputs=batch.policy_inputs, compute_values=critic
    )
    loss.backward()
    torch.testing.assert_close(actor.grad, batch.weights)
    torch.testing.assert_close(feature.grad, 2 * batch.weights * batch.extra["feature"])
    assert all(not value.requires_grad for value in sums.values())
    metrics = finish_metrics({key: float(value) for key, value in sums.items()})
    assert metrics["train/custom/loss"] == pytest.approx(0.40625)
    assert metrics["train/policy_loss"] == pytest.approx(0.7625)
    assert "train/loss" not in metrics
    assert "train/clip_fraction" not in metrics
    assert "train/bajie/policy_loss" not in metrics
    assert metrics["train/bajie/approx_kl"] == pytest.approx(-0.2)
    if critic:
        torch.testing.assert_close(parameter.grad, expected_grad)
        assert metrics["train/value_loss"] == pytest.approx(float(expected_value) / 2)
        assert metrics["train/realworld/value_loss"] == pytest.approx(
            float(expected_value)
        )
        assert "train/bajie/value_loss" not in metrics
    else:
        assert "train/value_loss" not in metrics
    assert loss.item() == pytest.approx(0.7625 + metrics.get("train/value_loss", 0.0))


@pytest.mark.parametrize("key", ["value_clip", "huber_delta"])
def test_scalar_loss_reports_the_invalid_coefficient(key):
    objective = loss_config(critic=True, **{key: "typo"}).build()
    batch = _batch()
    batch.returns = torch.ones(2)
    batch.old_values = torch.zeros(2)
    batch.value_weights = batch.weights
    outputs = RowOutputs(torch.zeros(2), values=torch.zeros(2))
    with pytest.raises(ValueError, match=f"algorithm.{key}"):
        objective.micro_batch_loss(outputs, batch)


def test_custom_metrics_accept_numbers_and_scalar_tensors():
    objective = loss_config(critic=False).build()
    batch = _batch()
    outputs = RowOutputs(torch.ones(2, requires_grad=True))

    def loss_fn(cfg, batch, outputs, reduce):
        loss = reduce(outputs["logprobs"])
        return loss, {"rows": 2, "total": 0.125, "weighted": loss}

    objective.policy_loss_fn = loss_fn
    _, sums = objective.micro_batch_loss(outputs, batch)
    for name, expected in (("rows", 2), ("total", 0.125), ("weighted", 0.375)):
        metric = sums[f"train/custom/{name}"]
        assert metric.device == batch.weights.device
        assert not metric.requires_grad
        assert metric.item() == expected


def _clipped(cfg, batch, outputs, reduce):
    ratio = (outputs["logprobs"] - batch["old_logprobs"]).exp()
    clipped = ratio.clamp(1 - cfg["clip_ratio_low"], 1 + cfg["clip_ratio_high"])
    advantage = batch["advantages"]
    terms = -torch.minimum(ratio * advantage, clipped * advantage)
    return torch.dot(batch["weights"], terms), {}


def test_custom_scalar_reduction_matches_the_clipped_surrogate():
    batch = _batch()
    outputs = RowOutputs(torch.tensor([0.7, 0.1], requires_grad=True))
    builtin = loss_config(critic=False).build()
    custom = loss_config(critic=False, policy_loss_fn=f"{__name__}:_clipped").build()
    expected, reference = builtin.micro_batch_loss(outputs, batch)
    actual, metrics = custom.micro_batch_loss(outputs, batch)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, outputs.logprobs),
        torch.autograd.grad(expected, outputs.logprobs),
    )
    for key, value in metrics.items():
        torch.testing.assert_close(value, reference[key])
    assert reference["train/clip_fraction"] > 0


@pytest.mark.parametrize(
    ("fn", "message"),
    [
        (lambda x, reduce: (reduce(x[:, None]), {}), "one term per row"),
        (lambda x, reduce: (reduce(x.sum()), {}), "one term per row"),
        (lambda x, reduce: (x, {}), "scalar loss"),
        (lambda x, reduce: (x.detach().sum(), {}), "detached loss"),
        (lambda x, reduce: (reduce(x), {"aux": x}), "metric 'aux'"),
    ],
)
def test_invalid_custom_losses_fail_before_backward(fn, message):
    objective = loss_config(critic=False).build()
    objective.policy_loss_fn = lambda cfg, batch, outputs, reduce: fn(
        outputs["logprobs"], reduce
    )
    outputs = RowOutputs(torch.ones(2, requires_grad=True))
    with pytest.raises(ValueError, match=f"policy_loss_fn.*{message}"):
        objective.micro_batch_loss(outputs, _batch())
