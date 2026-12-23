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

"""OpenPI (pi0 / pi0.5) as a policy backend."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from rehearsal.core.policy import BasePolicy, PolicyBackend
from rehearsal.core.specs import PolicySpec
from rehearsal.critics import critic_backend, validate_critic

#: Submodules sharded as units by name (projections between the experts).
SHARD_NAMES = frozenset(
    {
        "action_in_proj",
        "action_out_proj",
        "lm_head",
        "state_proj",
        "action_time_mlp_in",
        "action_time_mlp_out",
        "time_mlp_in",
        "time_mlp_out",
    }
)


#: Camera inputs share a row with the state, prompt and stored actor inputs.
_RESERVED_CAMERA_KEYS = frozenset(
    {
        "observation/state",
        "prompt",
        "tokenized_prompt",
        "tokenized_prompt_mask",
        "action",
        "model_action",
        "chains",
        "denoise_inds",
        "embodiment",
        "state_width",
    }
)


def _embodiment_ref(model: Any, name: str | None = None) -> str:
    """The OpenPI config selected by a single or derived actor.model."""
    ref = model.get("embodiment")
    if not isinstance(ref, str) or not ref.strip():
        prefix = f"embodiments.{name}." if name is not None else ""
        raise ValueError(
            f"Set {prefix}actor.model.embodiment to a built-in OpenPI config "
            "or a package.module:config import path."
        )
    return ref


def _shared_keys(model: Any) -> dict[str, Any]:
    """Keep the settings used by the shared actor and its optional critic."""
    shared = OmegaConf.to_container(model, resolve=True)
    for key in ("action_dim", "openpi_data", "embodiment"):
        shared.pop(key, None)
    for key in ("cameras", "action_env_dim"):
        shared["openpi"].pop(key, None)
    critic = shared.pop("critic", None)
    if model.add_value_head:
        shared["critic"] = critic_backend(model).shared_config(critic)
    return shared


def _differences(first: Any, other: Any, prefix: str = "") -> list[str]:
    if isinstance(first, dict) and isinstance(other, dict):
        return [
            name
            for key in sorted(set(first) | set(other))
            for name in _differences(first.get(key), other.get(key), f"{prefix}{key}.")
        ]
    return [] if first == other else [prefix.rstrip(".")]


class OpenPIBackend(PolicyBackend):
    name = "openpi"

    def build(self, model_cfg: Any) -> BasePolicy:
        from rehearsal.policies.openpi import get_model

        return get_model(model_cfg)

    def build_for_evaluation(self, model_cfg: Any) -> BasePolicy:
        from rehearsal.policies.openpi import get_model

        return get_model(model_cfg, actor_only=True)

    def validate_offline_cfg(self, cfg: Any, embodiment: Any) -> None:
        from rehearsal.policies.openpi.contracts import (
            checkpoint_contract,
            openpi_tokenizer_path,
            validate_checkpoint,
            validate_norm_stats,
        )
        from rehearsal.policies.openpi.dataconfig import get_openpi_config
        from rehearsal.policies.openpi.policy import Pi05PolicyConfig

        openpi = cfg.actor.model.openpi
        name = _embodiment_ref(cfg.actor.model)
        contract = checkpoint_contract(name)
        trained_for = contract.embodiment
        if trained_for != embodiment.name:
            raise ValueError(
                f"OpenPI config {name!r} was trained for "
                f"{trained_for!r}, not {embodiment.name!r}."
            )
        known = {field.name for field in dataclasses.fields(Pi05PolicyConfig)} - {
            "config_name"
        }
        unknown = sorted(set(openpi) - known)
        if unknown:
            raise ValueError(f"Unknown actor.model.openpi fields: {unknown}.")
        if openpi.noise_method != "flow_sde":
            raise ValueError("actor.model.openpi.noise_method must be flow_sde.")
        # The checkpoint's input contract is fixed by its training config.
        base = get_openpi_config(name).model
        for key in ("pi05", "discrete_state_input"):
            if key in openpi:
                if openpi[key] != getattr(base, key):
                    raise ValueError(
                        f"{name} was trained with {key}={getattr(base, key)!r}."
                    )
        cameras = openpi.cameras
        if not (OmegaConf.is_dict(cameras) and len(cameras) >= 1):
            raise ValueError(
                "actor.model.openpi.cameras must map OpenPI inputs to cameras."
            )
        for key in cameras:
            if not isinstance(key, str) or not key:
                raise ValueError("OpenPI camera keys must be nonempty strings.")
            if key in _RESERVED_CAMERA_KEYS or (
                cfg.actor.model.add_value_head and key.startswith("critic_")
            ):
                raise ValueError(
                    f"OpenPI camera key {key!r} is reserved for policy inputs."
                )
        size = openpi.image_resolution
        if not (
            OmegaConf.is_list(size)
            and len(size) == 2
            and all(type(x) is int and x > 0 for x in size)
        ):
            raise ValueError(
                "actor.model.openpi.image_resolution must be [height, width]."
            )
        expected_size = contract.image_resolution
        if expected_size is not None and tuple(size) != expected_size:
            raise ValueError(f"{name} requires image_resolution={expected_size}.")
        openpi_tokenizer_path()
        validate_checkpoint(name, cfg.actor.model.model_path)
        # A separate rollout copy (including a full-weights export) reads
        # normalization assets from its own checkpoint directory.
        if (
            not cfg.rollout.load_dir
            and cfg.rollout.model.model_path != cfg.actor.model.model_path
        ):
            validate_norm_stats(
                contract, Path(cfg.rollout.model.model_path).expanduser()
            )

    def validate_critic(self, cfg: Any) -> None:
        validate_critic(cfg)

    def model_config(self, configs: Mapping[str, Any]) -> Any:
        """Compute log-probabilities up to the widest robot's loss mask.

        Each robot keeps its own width and transforms under ``embodiments``.
        A single robot uses the same layout with index zero.
        """
        model = self._named_model_config(configs)
        model.openpi.action_env_dim = max(
            int(sub.openpi.action_env_dim) for sub in model.embodiments.values()
        )
        return model

    def validate_embodiments(self, cfgs: Mapping[str, Any]) -> None:
        """One policy serves all robots, each with its own OpenPI transforms."""
        from rehearsal.policies.openpi.dataconfig import get_openpi_config

        (first_name, first), *others = cfgs.items()
        first_ref = _embodiment_ref(first.actor.model, first_name)
        first_model = get_openpi_config(first_ref).model
        shared = _shared_keys(first.actor.model)
        for name, cfg in others:
            differ = _differences(shared, _shared_keys(cfg.actor.model))
            if differ:
                raise ValueError(
                    "One policy serves every embodiment; actor.model of "
                    f"{first_name} and {name} differs in {differ}."
                )
            ref = _embodiment_ref(cfg.actor.model, name)
            other_model = get_openpi_config(ref).model
            if dataclasses.asdict(first_model) != dataclasses.asdict(other_model):
                raise ValueError(
                    f"OpenPI configs {first_ref} and {ref} are different models; one "
                    "checkpoint serves every embodiment."
                )

    def validate_replay_input(
        self, inputs: Mapping[str, Any], embodiment_index: int
    ) -> None:
        """A stored row's camera transforms must match its sample's embodiment."""
        import torch

        index = inputs.get("embodiment")
        if (
            not isinstance(index, torch.Tensor)
            or index.ndim != 0
            or index.dtype == torch.bool
            or index.is_floating_point()
            or index.is_complex()
            or index.item() != embodiment_index
        ):
            raise ValueError(
                f"Expected OpenPI embodiment index {embodiment_index}, got {index!r}."
            )

    def spec(self, cfg: Any) -> PolicySpec:
        model = cfg.actor.model
        return PolicySpec(
            chunk_length=int(model.num_action_chunks),
            action_dim=int(model.action_dim),
            cameras=tuple(model.openpi.cameras.values()),
            has_value_head=bool(model.add_value_head),
        )

    def load_trained_weights(self, model: BasePolicy, checkpoint: Any) -> None:
        from rehearsal.policies.openpi.checkpoint import (
            load_openpi_state_dict,
            read_full_weights,
        )

        path = (
            Path(str(checkpoint)).expanduser()
            / "actor/model_state_dict/full_weights.pt"
        )
        load_openpi_state_dict(model, read_full_weights(path))

    def shard_units(self, model: BasePolicy) -> list[Any]:
        """Actor and critic each supply their own inner FSDP units."""
        actor = getattr(model, "actor", model)
        block = "GemmaDecoderLayer" if actor.config.train_expert_only else "GemmaMLP"
        classes = {block, "SiglipVisionEmbeddings", "GemmaRotaryEmbedding"}
        units = []
        for name, module in actor.named_modules():
            if module is actor or not any(True for _ in module.parameters()):
                continue
            if (
                type(module).__name__ in classes
                or name.rsplit(".", 1)[-1] in SHARD_NAMES
            ):
                units.append(module)
        if actor is not model:
            units.extend(model.critic.shard_units())
        depth = {id(m): name.count(".") for name, m in model.named_modules()}
        return sorted(units, key=lambda module: -depth[id(module)])

    def optimizer_groups(
        self, model_cfg: Any, optim: Any, *, with_critic: bool
    ) -> dict[str, tuple[str, float]]:
        groups = super().optimizer_groups(model_cfg, optim, with_critic=with_critic)
        if with_critic:
            lr = critic_backend(model_cfg).backbone_lr(model_cfg.critic, optim.value_lr)
            groups["critic_backbone"] = ("critic", float(lr))
        return groups

    def optimizer_group(self, parameter_name: str) -> str:
        if parameter_name.startswith("critic.backbone."):
            return "critic_backbone"
        if parameter_name.startswith("critic."):
            return "critic"
        return "policy"

    def forward_rows(
        self, model: BasePolicy, policy_inputs: dict[str, Any], *, with_values: bool
    ) -> Any:
        from rehearsal.core.policy import RowOutputs

        outputs = model(forward_inputs=policy_inputs, compute_values=with_values)
        rows = outputs["logprobs"].shape[0]
        logprobs = outputs["logprobs"].float().reshape(rows, -1).sum(dim=-1)
        # Critic diagnostics stay with the critic, even for matching names.
        extra = {
            key: value
            for key, value in outputs.items()
            if key not in {"logprobs", "values", "critic"}
        }
        if not with_values:
            return RowOutputs(logprobs=logprobs, extra=extra)
        critic = outputs["critic"]
        logits = critic.get("value_logits")
        return RowOutputs(
            logprobs=logprobs,
            values=outputs["values"].float().reshape(rows),
            value_logits=None if logits is None else logits.reshape(rows, -1),
            value_support=critic.get("value_support"),
            extra=extra,
        )
