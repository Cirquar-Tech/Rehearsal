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

import asyncio
import threading

import pytest
import torch

from rehearsal.core.policy import BasePolicy
from rehearsal.services.policy import LocalPolicyService

CHUNK, ACTION_DIM = 2, 3


class FakePolicy:
    """Rows depend only on their own observation ``x``."""

    def __init__(self, *, critic: bool = True, inputs: dict | None = None) -> None:
        self.critic = critic
        self.inputs = inputs
        self.calls: list[tuple[int, str, bool]] = []
        self.threads = set()

    def predict_action_batch(self, env_obs, mode):
        self.threads.add(threading.current_thread())
        x = env_obs["x"]
        rows = int(x.shape[0])
        self.calls.append((rows, mode, torch.is_grad_enabled()))
        actions = x.reshape(rows, 1, 1).expand(rows, CHUNK, ACTION_DIM) + 0.5
        logprobs = (
            x.reshape(rows, 1, 1) * 0.1
            + torch.arange(CHUNK * ACTION_DIM).reshape(1, CHUNK, ACTION_DIM)
        ).to(torch.bfloat16)
        inputs = self.inputs or {
            "chains": x.reshape(rows, 1).repeat(1, 4),
            "nested": {"tokens": (x.reshape(rows, 1) + 1).long()},
        }
        return actions.numpy(), {
            "prev_logprobs": logprobs,
            "prev_values": x.reshape(rows, 1) * 10 if self.critic else None,
            "forward_inputs": inputs,
        }

    def predict_value_batch(self, env_obs):
        self.threads.add(threading.current_thread())
        x = env_obs["x"]
        self.calls.append((len(x), "value", torch.is_grad_enabled()))
        return (x * 10).bfloat16()


def _obs(value: float) -> dict:
    return {
        "x": torch.tensor([value]),
        "task_descriptions": [f"task {value}"],
        "embodiments": ["realworld"],
    }


def _run(service, coroutines):
    async def main():
        return await asyncio.gather(*coroutines(service))

    try:
        return asyncio.run(main())
    finally:
        service.close()


def test_concurrent_branches_share_one_predict_call_and_get_their_own_rows():
    policy = FakePolicy()
    service = LocalPolicyService(policy, max_batch=4, max_delay_s=30.0)
    service.version = 7
    acts = _run(service, lambda s: [s.act(_obs(float(i))) for i in range(4)])

    assert policy.calls == [(4, "train", False)]
    for index, act in enumerate(acts):
        assert act.version == 7
        assert act.actions.shape == (CHUNK, ACTION_DIM)
        assert torch.all(act.actions == index + 0.5)
        expected = (
            (torch.tensor(float(index)) * 0.1 + torch.arange(CHUNK * ACTION_DIM))
            .to(torch.bfloat16)
            .float()
            .sum()
        )
        assert act.logprob.dtype == torch.float32 and act.logprob.ndim == 0
        assert act.logprob == expected
        assert act.value == pytest.approx(index * 10.0)
        assert torch.equal(act.policy_inputs["chains"], torch.full((4,), float(index)))
        assert act.policy_inputs["nested"]["tokens"].item() == index + 1
        chains = act.policy_inputs["chains"]
        # Each row owns its storage, so serializing it never carries the batch.
        assert chains.untyped_storage().nbytes() == chains.numel() * 4


def test_seeded_actions_batch_in_row_order_without_changing_policy_inputs():
    class Policy(FakePolicy):
        def predict_action_batch(self, env_obs, mode, *, sampling_seeds=None):
            assert set(env_obs) == {"x", "task_descriptions", "embodiments"}
            assert env_obs["embodiments"] == ["realworld"] * len(env_obs["x"])
            if sampling_seeds is not None:
                assert sampling_seeds == [81, 0]
                assert env_obs["x"].tolist() == [1.0, 3.0]
            return super().predict_action_batch(env_obs, mode)

    policy = Policy()
    service = LocalPolicyService(policy, max_batch=2, max_delay_s=0.1)
    first, plain, second, value = _run(
        service,
        lambda s: [
            s.act(_obs(1.0), sampling_seed=81),
            s.act(_obs(2.0)),
            s.act(_obs(3.0), sampling_seed=0),
            s.value(_obs(4.0)),
        ],
    )
    assert sorted(policy.calls) == [
        (1, "train", False),
        (1, "value", False),
        (2, "train", False),
    ]
    for i, act in enumerate((first, plain, second), start=1):
        assert set(act.policy_inputs) == {"chains", "nested"}
        assert act.value.item() == i * 10
    assert value.item() == 40


@pytest.mark.parametrize("operation", ["act", "value"])
def test_observations_of_other_shapes_are_predicted_apart(operation):
    # The dataset's first frame and the world model's may differ in size.
    policy = FakePolicy()
    service = LocalPolicyService(policy, max_batch=4, max_delay_s=0.05)

    def observation(index: int) -> dict:
        size = 2 if index % 2 else 4
        return {**_obs(float(index)), "image": torch.zeros(1, size, size, 3)}

    outputs = _run(
        service, lambda s: [getattr(s, operation)(observation(i)) for i in range(4)]
    )
    expected = "train" if operation == "act" else "value"
    assert policy.calls == [(2, expected, False)] * 2
    for index, result in enumerate(outputs):
        if operation == "act":
            assert torch.all(result.actions == index + 0.5)
        else:
            assert result == 10 * index


def test_interleaved_actions_and_bootstraps_share_one_thread_but_separate_batches():
    policy = FakePolicy()
    service = LocalPolicyService(policy, max_batch=2, max_delay_s=0.1)
    first, a, second, b = _run(
        service,
        lambda s: [
            s.act(_obs(1.0)),
            s.value(_obs(2.0)),
            s.act(_obs(3.0)),
            s.value(_obs(4.0)),
        ],
    )
    assert policy.calls == [(2, "train", False), (2, "value", False)]
    (worker,) = policy.threads
    assert not worker.is_alive()
    assert (first.value, second.value) == (10, 30)
    assert (a, b) == (20, 40)
    for value in (a, b):
        assert value.device.type == "cpu" and value.dtype == torch.float32
        assert value.ndim == 0 and value.untyped_storage().nbytes() == 4

    metrics = service.take_metrics()
    prefix = "perf/rollout/policy/"
    assert metrics[prefix + "items"] == 4
    assert metrics[prefix + "batches"] == 2
    assert metrics[prefix + "value_items"] == 2
    assert metrics[prefix + "value_batches"] == 1
    assert metrics[prefix + "value_time"] >= 0
    assert not service.take_metrics()


def test_action_only_plugin_does_not_sample_actions_for_bootstrap():
    class Actor(BasePolicy):
        def predict_action_batch(self, env_obs, mode="train", compute_values=True):
            return FakePolicy(critic=False).predict_action_batch(env_obs, mode)

        def forward(self, forward_inputs, compute_values=False):
            raise AssertionError("Unexpected training forward")

    service = LocalPolicyService(Actor(), max_batch=1, max_delay_s=0)

    async def run():
        with pytest.raises(NotImplementedError, match="bootstrap"):
            await service.value(_obs(1.0))
        assert (await service.act(_obs(2.0))).value is None

    try:
        asyncio.run(run())
    finally:
        service.close()


def test_acts_without_a_critic_have_no_value():
    service = LocalPolicyService(FakePolicy(critic=False), max_batch=1, max_delay_s=0.0)
    (act,) = _run(service, lambda s: [s.act(_obs(1.0))])
    assert act.value is None


def test_training_inputs_must_be_tensors():
    policy = FakePolicy(inputs={"prompt": ["a", "b"]})
    service = LocalPolicyService(policy, max_batch=1, max_delay_s=0.0)
    with pytest.raises(TypeError, match="'prompt'"):
        _run(service, lambda s: [s.act(_obs(1.0))])
