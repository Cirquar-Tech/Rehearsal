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
from torch import nn

from rehearsal.policies.openpi.checkpoint import checkpoint_name, load_openpi_state_dict


class _CheckpointFixture(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_parameter("backbone_weight", nn.Parameter(torch.zeros(2, 2)))


class _Pair(nn.Module):
    checkpoint_prefix = "qwen_critic."

    def __init__(self):
        super().__init__()
        self.actor = _CheckpointFixture()
        self.critic = nn.Linear(2, 1)


def test_resume_cannot_swap_critic_namespaces():
    model = _Pair()
    with pytest.raises(RuntimeError, match="Expected qwen_critic"):
        load_openpi_state_dict(model, model.state_dict())


def test_native_actor_and_critic_weights_load_independently():
    model = _Pair()
    current = {
        checkpoint_name(k, critic_prefix=model.checkpoint_prefix): v
        for k, v in model.state_dict().items()
    }
    assert set(current) == {"backbone_weight", "qwen_critic.weight", "qwen_critic.bias"}
    with pytest.raises(RuntimeError, match="Missing key"):
        load_openpi_state_dict(model, {"backbone_weight": current["backbone_weight"]})
    with pytest.raises(RuntimeError, match="size mismatch"):
        model.critic = nn.Linear(2, 3)
        load_openpi_state_dict(model, current)


@pytest.mark.parametrize(
    ("state_dict", "expected"),
    (
        ({}, "missing keys"),
        (
            {
                "backbone_weight": torch.ones(2, 2),
                "unknown.weight": torch.ones(1),
            },
            "unexpected keys",
        ),
    ),
)
def test_checkpoint_rejects_unknown_mismatches(state_dict, expected):
    model = _CheckpointFixture()

    with pytest.raises(RuntimeError, match=expected):
        load_openpi_state_dict(
            model,
            state_dict,
        )


def test_standalone_mlp_head_is_not_part_of_an_actor_checkpoint():
    model = _CheckpointFixture()
    with pytest.raises(RuntimeError, match="unexpected keys"):
        load_openpi_state_dict(
            model, {**model.state_dict(), "value_head.mlp.0.weight": torch.ones(1)}
        )


def _openpi_backend():
    from omegaconf import OmegaConf

    from rehearsal.policies import policy_backend
    from rehearsal.policies.openpi.backend import OpenPIBackend

    backend = policy_backend(
        OmegaConf.create({"actor": {"model": {"model_type": "openpi"}}})
    )
    assert isinstance(backend, OpenPIBackend)
    return backend


def test_load_trained_weights_reads_a_runner_checkpoint(tmp_path):
    """A runner checkpoint directory (global_step_N) loads."""
    root = tmp_path / "global_step_3"
    layout = "actor/model_state_dict"
    (root / layout).mkdir(parents=True)
    trained = {
        "backbone_weight": torch.full((2, 2), 3.0),
        "qwen_critic.weight": torch.full((1, 2), 4.0),
        "qwen_critic.bias": torch.full((1,), 5.0),
    }
    torch.save(trained, root / layout / "full_weights.pt")
    model = _Pair()
    _openpi_backend().load_trained_weights(model, str(root))
    torch.testing.assert_close(model.actor.backbone_weight, trained["backbone_weight"])
    torch.testing.assert_close(model.critic.weight, trained["qwen_critic.weight"])
    # Simulator evaluation needs only the actor, even for a PPO checkpoint.
    actor = _CheckpointFixture()
    _openpi_backend().load_trained_weights(actor, str(root))
    torch.testing.assert_close(actor.backbone_weight, trained["backbone_weight"])


def test_load_trained_weights_requires_every_rl_head(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        "rehearsal.policies.openpi.checkpoint.load_openpi_state_dict",
        lambda model, state_dict, **kwargs: calls.append((model, state_dict, kwargs)),
    )
    root = tmp_path / "run" / "global_step_1"
    (root / "actor/model_state_dict").mkdir(parents=True)
    torch.save({"w": torch.ones(1)}, root / "actor/model_state_dict/full_weights.pt")
    model = _CheckpointFixture()
    # A Path and "~" both resolve.
    monkeypatch.setenv("HOME", str(tmp_path))
    _openpi_backend().load_trained_weights(model, "~/run/global_step_1")
    ((target, state_dict, kwargs),) = calls
    assert target is model and list(state_dict) == ["w"]
    assert not kwargs


def test_load_trained_weights_rejects_a_partial_checkpoint(tmp_path):
    root = tmp_path / "global_step_2"
    (root / "actor/model_state_dict").mkdir(parents=True)
    torch.save(
        {"backbone_weight": torch.ones(2, 2)},
        root / "actor/model_state_dict/full_weights.pt",
    )
    # A trained checkpoint carries every RL head; none may be left at init.
    with pytest.raises(RuntimeError, match="Missing key"):
        _openpi_backend().load_trained_weights(_Pair(), root)


def test_load_trained_weights_names_the_expected_files(tmp_path):
    root = tmp_path / "global_step_9"
    (root / "actor").mkdir(parents=True)
    with pytest.raises(FileNotFoundError) as error:
        _openpi_backend().load_trained_weights(_CheckpointFixture(), root)
    assert str(root / "actor/model_state_dict/full_weights.pt") in str(error.value)


def test_policy_backend_base_cannot_load_trained_weights():
    from types import SimpleNamespace

    from rehearsal.core.policy import PolicyBackend

    backend = SimpleNamespace(name="base")
    with pytest.raises(NotImplementedError, match="'base' cannot load trained weights"):
        PolicyBackend.load_trained_weights(backend, None, "/your/path/checkpoint")
