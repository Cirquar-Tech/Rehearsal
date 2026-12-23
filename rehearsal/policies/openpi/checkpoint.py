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

"""Strict checkpoint loading rules for REHEARSAL's OpenPI models."""

from collections.abc import Mapping
from pathlib import Path

import torch
from torch import nn

_TIED_EMBEDDING_ALIAS = (
    "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
)
UNUSED_EXPERT_HEAD = "paligemma_with_expert.gemma_expert.lm_head.weight"


def read_full_weights(path: Path) -> dict[str, torch.Tensor]:
    """Map the file so actor-only evaluation need not read the critic tensors."""
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


# Actor-only loading must also recognize the historical distributional head.
CRITIC_PREFIXES = ("critic.", "qwen_critic.")


def checkpoint_name(name: str, *, critic_prefix: str) -> str:
    """Keep OpenPI's native tensor names and the selected value namespace."""
    if name.startswith("critic."):
        return critic_prefix + name.removeprefix("critic.")
    return name.removeprefix("actor.")


def load_openpi_state_dict(
    model: nn.Module,
    state_dict: Mapping[str, torch.Tensor],
    *,
    initialize_unused_expert_head: bool = False,
) -> None:
    """Load the native OpenPI SFT export or a complete Rehearsal checkpoint.

    SFT initializes the actor alone. The critic is built separately from
    its own checkpoint and has no missing-key exemptions during resume.
    """
    if not initialize_unused_expert_head:
        actor, critic = {}, {}
        # Evaluation builds no critic and needs neither its assets nor its plugin.
        prefix = getattr(model, "checkpoint_prefix", None)
        for key, tensor in state_dict.items():
            if not key.startswith(CRITIC_PREFIXES):
                actor[key] = tensor
            elif prefix is not None:
                if not key.startswith(prefix):
                    raise RuntimeError(f"Expected {prefix} critic weights, got {key}.")
                critic[key.removeprefix(prefix)] = tensor
        if prefix is not None:
            model.critic.load_state_dict(critic)
            model = model.actor
        state_dict = actor
    if initialize_unused_expert_head and UNUSED_EXPERT_HEAD not in state_dict:
        # Native OpenPI SFT does not save this head. Action forwards consume
        # expert hidden states, never vocabulary logits; match the explicit
        # deterministic initialization used by the JAX conversion tool.
        with torch.no_grad():
            model.get_parameter(UNUSED_EXPERT_HEAD).zero_()
    incompatible = model.load_state_dict(state_dict, strict=False)
    allowed_missing = {_TIED_EMBEDDING_ALIAS}
    if initialize_unused_expert_head:
        allowed_missing.add(UNUSED_EXPERT_HEAD)
    rejected_missing = sorted(set(incompatible.missing_keys) - allowed_missing)
    rejected_unexpected = sorted(incompatible.unexpected_keys)
    if rejected_missing or rejected_unexpected:
        details = []
        if rejected_missing:
            details.append(f"missing keys: {rejected_missing}")
        if rejected_unexpected:
            details.append(f"unexpected keys: {rejected_unexpected}")
        raise RuntimeError(
            "OpenPI checkpoint is incompatible with REHEARSAL's Transformers 5 "
            "model contract (" + "; ".join(details) + ")"
        )
