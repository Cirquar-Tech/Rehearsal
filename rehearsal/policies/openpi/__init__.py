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

"""Build a pi0.5 actor and its optional critic."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from omegaconf import DictConfig

from rehearsal.critics import critic_backend
from rehearsal.utils.seeding import isolated_seed

if TYPE_CHECKING:
    from rehearsal.core.policy import BasePolicy
    from rehearsal.policies.openpi.policy import Pi05PolicyConfig


def get_policy_config(cfg: DictConfig) -> Pi05PolicyConfig:
    """The policy config of ``actor.model``, without loading weights."""
    from rehearsal.policies.openpi.dataconfig import get_openpi_config
    from rehearsal.policies.openpi.policy import Pi05PolicyConfig

    train_config = get_openpi_config(
        cfg.embodiment,
        model_path=cfg.model_path,
        data_kwargs=cfg.openpi_data,
    )
    settings = vars(train_config.model) | dict(cfg.openpi)
    settings.update(action_chunk=cfg.num_action_chunks, num_steps=cfg.num_steps)
    return Pi05PolicyConfig(config_name=cfg.embodiment, **settings)


def with_critic(actor: BasePolicy, model_cfg: DictConfig) -> BasePolicy:
    """Attach the configured value model only to a policy trained with one."""
    if not model_cfg.add_value_head:
        return actor
    seed = model_cfg.critic.init_seed
    # Importing the plugin or constructing its cached backend may draw random
    # numbers. Start weight initialization at the same point on a cache hit.
    with isolated_seed(seed):
        from rehearsal.policies.openpi.actor_critic import ActorCritic

        backend = critic_backend(model_cfg)
    with isolated_seed(seed):
        critic = backend.build(model_cfg, dtype=torch.float32)
    return ActorCritic(actor, critic, checkpoint_prefix=backend.checkpoint_prefix)


def _weights(checkpoint_dir: Path) -> tuple[dict[str, torch.Tensor], bool]:
    """The weights to load, and whether they are an OpenPI SFT export (whose
    RL heads are new) rather than a Rehearsal checkpoint's full weights."""
    import safetensors.torch

    from rehearsal.policies.openpi.checkpoint import read_full_weights
    from rehearsal.policies.openpi.contracts import checkpoint_weights

    path, sft = checkpoint_weights(checkpoint_dir)
    if sft:
        return safetensors.torch.load_file(str(path), device="cpu"), True
    return read_full_weights(path), False


def openpi_transforms(
    config_name: str, data_config: Any, norm_stats: dict[str, Any]
) -> tuple[list[Any], list[Any]]:
    """The input and output transforms of OpenPI config ``config_name`` as its
    SFT served them: its data and model transforms around the normalization
    by ``norm_stats``, with bounded actions where its checkpoint contract
    declares them."""
    import openpi.transforms as transforms

    from rehearsal.policies.openpi.contracts import checkpoint_contract
    from rehearsal.policies.openpi.normalization import Unnormalize

    quantiles = data_config.use_quantile_norm
    inputs = [
        transforms.InjectDefaultPrompt(None),
        *data_config.data_transforms.inputs,
        transforms.Normalize(norm_stats, use_quantiles=quantiles),
        *data_config.model_transforms.inputs,
    ]
    outputs = [
        *data_config.model_transforms.outputs,
        Unnormalize(
            norm_stats,
            use_quantiles=quantiles,
            bounded_actions=checkpoint_contract(config_name).bounded_actions,
        ),
        *data_config.data_transforms.outputs,
    ]
    return inputs, outputs


def get_model(cfg: DictConfig, *, actor_only: bool = False) -> BasePolicy:
    """Build the actor from OpenPI SFT or trained weights. The optional critic is separate."""
    from rehearsal.policies.openpi.checkpoint import load_openpi_state_dict
    from rehearsal.policies.openpi.policy import Pi05Policy

    config = get_policy_config(cfg)
    checkpoint_dir = Path(str(cfg.model_path)).expanduser()
    actor = Pi05Policy(config)
    if config.train_expert_only:
        actor.freeze_vlm()
    state, sft = _weights(checkpoint_dir)
    if sft:
        load_openpi_state_dict(actor, state, initialize_unused_expert_head=True)
        del state
    actor.paligemma_with_expert.to_bfloat16_for_selected_params("float32")
    actor.set_embodiments(
        {
            name: _embodiment(sub, str(cfg.model_path), checkpoint_dir)
            for name, sub in cfg.embodiments.items()
        }
    )

    model = actor if actor_only else with_critic(actor, cfg)
    if not sft:
        load_openpi_state_dict(model, state)
    return model


def _transforms(
    config_name: str, train_config: Any, config: Any, checkpoint_dir: Path
) -> tuple[list[Any], list[Any]]:
    """The transforms of OpenPI config ``config_name`` (its ``train_config``,
    for the policy ``config``), with the statistics stored in the checkpoint."""
    from openpi.training import checkpoints as openpi_checkpoints

    data_config = train_config.data.create(train_config.assets_dirs, config)
    if data_config.asset_id is None:
        raise ValueError("The OpenPI data config names no asset id for norm stats.")
    # The statistics the checkpoint was trained with, not the config's.
    norm_stats = openpi_checkpoints.load_norm_stats(
        os.path.join(checkpoint_dir, "assets"), data_config.asset_id
    )
    return openpi_transforms(config_name, data_config, norm_stats)


def _embodiment(cfg: DictConfig, model_path: str, checkpoint_dir: Path) -> Any:
    """The robot's cameras, action width and transforms with normalization
    statistics from the shared checkpoint at ``model_path``."""
    import openpi.transforms as transforms

    from rehearsal.policies.openpi.dataconfig import get_openpi_config
    from rehearsal.policies.openpi.policy import PolicyEmbodiment

    config = get_policy_config(cfg)
    train_config = get_openpi_config(
        cfg.embodiment, model_path=model_path, data_kwargs=cfg.openpi_data
    )
    inputs, outputs = _transforms(cfg.embodiment, train_config, config, checkpoint_dir)
    return PolicyEmbodiment(
        cameras=dict(config.cameras),
        action_dim=int(cfg.action_dim),
        action_env_dim=int(config.action_env_dim),
        inputs=transforms.compose(inputs),
        outputs=transforms.compose(outputs),
    )
