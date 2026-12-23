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

"""Exercise the real PPO composition with tiny independent models."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from _fakes.critic import StateCritic
from _fakes.qwen_critic import critic, observations
from omegaconf import OmegaConf
from torch import nn

pytest.importorskip("openpi")

from rehearsal.critics.qwen.model import (
    QwenDistributionalCritic,
)
from rehearsal.policies import openpi
from rehearsal.policies.openpi.actor_critic import ActorCritic
from rehearsal.policies.openpi.backend import OpenPIBackend
from rehearsal.training.losses import policy_terms


def prepare(obs):
    return SimpleNamespace(batch={"state": obs["states"] + 1})


class _Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.mean = nn.Linear(14, 1)
        self.prepare_observation = Mock(side_effect=prepare)

    def sample_actions(self, prepared, mode, *, sampling_seeds=None):
        state = prepared.batch["state"]
        actions = self.mean(state) + torch.randn((len(state), 1))
        return actions, {
            "prev_logprobs": self.mean(state),
            "prev_values": None,
            "forward_inputs": {"state": state},
        }

    def forward(self, forward_inputs):
        assert set(forward_inputs) == {"state"}
        return {"logprobs": self.mean(forward_inputs["state"])}


def test_only_ppo_training_builds_a_critic(monkeypatch, tmp_path):
    """The same actor checkpoint serves GRPO, PPO and standalone evaluation."""
    from rehearsal.policies.openpi import policy

    class Actor(_Actor):
        def __init__(self, config=None):
            super().__init__()
            self.paligemma_with_expert = nn.Module()
            self.paligemma_with_expert.gemma_expert = nn.Module()
            self.paligemma_with_expert.gemma_expert.lm_head = nn.Linear(1, 1)
            self.paligemma_with_expert.to_bfloat16_for_selected_params = Mock()
            self.set_embodiments = Mock()

    import safetensors.torch

    actor = Actor()
    safetensors.torch.save_file(actor.state_dict(), tmp_path / "model.safetensors")
    config = SimpleNamespace(train_expert_only=False)
    monkeypatch.setattr(policy, "Pi05Policy", Actor)
    monkeypatch.setattr(openpi, "get_policy_config", lambda cfg: config)
    robot = object()
    monkeypatch.setattr(openpi, "_embodiment", lambda *args: robot)
    load = Mock(return_value=critic())
    monkeypatch.setattr(QwenDistributionalCritic, "from_local_checkpoint", load)

    backend = OpenPIBackend()
    cfg = OmegaConf.create(
        {
            "model_path": str(tmp_path),
            "embodiment": "tiny",
            "openpi_data": {},
            "openpi": {"action_env_dim": 14},
            "add_value_head": False,
        }
    )
    built = backend.build(backend.model_config({"robot": cfg}))
    assert isinstance(built, Actor)
    built.set_embodiments.assert_called_once_with({"robot": robot})
    cfg.add_value_head = True
    evaluated = backend.build_for_evaluation(backend.model_config({"robot": cfg}))
    assert isinstance(evaluated, Actor)
    torch.testing.assert_close(evaluated.mean.weight, actor.mean.weight)
    load.assert_not_called()

    cfg.critic = {
        "type": "_fakes.critic:StateCriticBackend",
        "scale": 0.25,
        "init_seed": 17,
    }
    external = backend.build(backend.model_config({"robot": cfg}))
    assert external.checkpoint_name("critic.scale") == "critic.scale"
    assert external.critic.scale.item() == 0.25
    load.assert_not_called()

    cfg.critic = {
        "type": "qwen_distributional",
        "init_seed": 17,
        "model_path": "/your/path/qwen",
        "state_dim": 14,
        "views": {"front": "Front"},
    }
    model = backend.build(backend.model_config({"robot": cfg}))
    assert isinstance(model, ActorCritic)
    assert model.critic is load.return_value
    assert list(model.critic.embodiments) == ["robot"]
    assert (
        model.checkpoint_name("critic.backbone.weight") == "qwen_critic.backbone.weight"
    )
    load.assert_called_once()


def test_only_known_checkpoint_namespaces_are_exportable():
    with pytest.raises(ValueError, match="checkpoint prefix"):
        ActorCritic(_Actor(), critic(), checkpoint_prefix="unknown.")


def test_ppo_checkpoint_overrides_fresh_value_head(tmp_path):
    model = ActorCritic(_Actor(), critic(bins=2), checkpoint_prefix="qwen_critic.")
    state = {model.checkpoint_name(k): v for k, v in model.state_dict().items()}
    key = "qwen_critic.value_head.projection.weight"
    state[key] = torch.full_like(state[key], 0.25)
    directory = tmp_path / "actor/model_state_dict"
    directory.mkdir(parents=True)
    torch.save(state, directory / "full_weights.pt")

    OpenPIBackend().load_trained_weights(model, tmp_path)
    assert torch.equal(model.critic.value_head.projection.weight, state[key])


@pytest.mark.parametrize("bins", [2, 201])
@pytest.mark.parametrize("proprio", [True, False])
def test_value_does_not_call_actor_or_draw_sampling_noise(monkeypatch, bins, proprio):
    model = ActorCritic(_Actor(), critic(bins=bins, proprio=proprio)).eval()
    obs = observations()
    _, rollout = model.predict_action_batch(obs)
    model.actor.prepare_observation.assert_called_once()
    # Reconstruct the original flat record independently of the PPO packer.
    state = obs["states"] + 1
    local = model.critic.prepare_inputs(obs, state if proprio else None)
    legacy = {
        "state": state,
        "critic_input_ids": local["input_ids"],
        "critic_attention_mask": local["attention_mask"],
        "critic_mm_token_type_ids": local["mm_token_type_ids"],
        "critic_image_grid_thw": local["image_grid_thw"],
        "critic_pixel_values": local["pixel_values"],
        "critic_state": local["state"],
    }
    torch.testing.assert_close(rollout["forward_inputs"], legacy, rtol=0, atol=0)
    replayed = model(legacy, compute_values=True)
    assert set(replayed["critic"]) == {"value_logits", "value_support"}
    torch.testing.assert_close(
        replayed["values"], rollout["prev_values"], rtol=0, atol=0
    )
    if proprio:
        torch.testing.assert_close(
            rollout["forward_inputs"]["critic_state"], obs["states"] + 1
        )
    model.actor.prepare_observation.reset_mock()
    monkeypatch.setattr(model.actor, "sample_actions", Mock(side_effect=AssertionError))
    before = torch.random.get_rng_state()
    values = model.predict_value_batch(obs)
    assert torch.equal(before, torch.random.get_rng_state())
    assert model.actor.prepare_observation.call_count == int(proprio)
    assert values.shape == (2,) and values.dtype == torch.float32
    assert not values.requires_grad
    torch.testing.assert_close(values, rollout["prev_values"].reshape(-1))


def test_actor_only_never_calls_critic(monkeypatch):
    model = ActorCritic(_Actor(), critic()).eval()
    monkeypatch.setattr(model.critic, "predict", Mock(side_effect=AssertionError))
    monkeypatch.setattr(model.critic, "forward", Mock(side_effect=AssertionError))
    _, row = model.predict_action_batch(observations(), compute_values=False)
    assert row["prev_values"] is None
    assert set(row["forward_inputs"]) == {"state"}
    assert set(model(row["forward_inputs"])) == {"logprobs"}


def test_sampling_seeds_reach_only_the_actor(monkeypatch):
    model = ActorCritic(_Actor(), critic()).eval()
    obs = observations()
    sample = Mock(return_value=model.actor.sample_actions(prepare(obs), "train"))
    monkeypatch.setattr(model.actor, "sample_actions", sample)
    _, row = model.predict_action_batch(obs, sampling_seeds=[2, 11])
    assert sample.call_args.kwargs == {"sampling_seeds": [2, 11]}
    assert "sampling_seeds" not in row["forward_inputs"]


def test_plugin_logprobs_cannot_change_the_policy_ratio_or_gradients():
    class DiagnosticCritic(StateCritic):
        def forward(self, inputs):
            values = super().forward(inputs)["values"]
            self.output = {
                "values": values,
                "logprobs": values,
                "features": inputs["state"],
            }
            return self.output

    model = ActorCritic(_Actor(), DiagnosticCritic(0.0625, torch.float32))
    nn.init.zeros_(model.actor.mean.weight)
    nn.init.zeros_(model.actor.mean.bias)
    _, rollout = model.predict_action_batch({"states": torch.ones(2, 14)})
    inputs = rollout["forward_inputs"]
    replay = model(inputs, compute_values=True)
    plugin = model.critic.output
    assert replay["values"] is plugin["values"]
    assert replay["critic"]["features"] is plugin["features"]
    assert replay["critic"]["logprobs"] is plugin["logprobs"]
    assert torch.equal(replay["logprobs"], rollout["prev_logprobs"])

    rows = OpenPIBackend().forward_rows(model, inputs, with_values=True)
    terms = policy_terms(
        rows.logprobs,
        rollout["prev_logprobs"].flatten(),
        torch.ones(2),
        clip_ratio_low=0.2,
        clip_ratio_high=0.2,
    )
    torch.testing.assert_close(terms.ratio, torch.ones(2))
    terms.loss.mean().backward()
    torch.testing.assert_close(model.actor.mean.weight.grad, torch.full((1, 14), -2.0))
    assert model.critic.scale.grad is None
    model.zero_grad(set_to_none=True)
    rows.values.mean().backward()
    assert all(p.grad is None for p in model.actor.parameters())
    assert model.critic.scale.grad.item() == 2.0


def test_replay_graphs_do_not_share_gradients():
    model = ActorCritic(_Actor(), critic(freeze=False, bins=2))
    _, row = model.predict_action_batch(observations())
    output = OpenPIBackend().forward_rows(
        model, row["forward_inputs"], with_values=True
    )
    torch.testing.assert_close(output.values, row["prev_values"].reshape(-1))
    torch.testing.assert_close(output.value_support, model.critic.value_head.support)
    output.logprobs.sum().backward()
    assert model.actor.mean.weight.grad is not None
    assert all(p.grad is None for p in model.critic.parameters())
    model.zero_grad(set_to_none=True)
    output.value_logits.sum().backward()
    assert all(p.grad is None for p in model.actor.parameters())
    assert model.critic.value_head.projection.weight.grad is not None
    assert model.critic.backbone.embedding.weight.grad is not None
