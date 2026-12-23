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

"""CPU-only configuration and local asset checks for the Qwen critic."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

#: Attention of the Qwen critic's vision tower. ``sdpa`` attends each image
#: separately in every block; ``flash_attention_3`` (Hopper GPUs, the
#: ``flash_attn_3`` package) attends all images of a batch in one varlen call.
VISION_ATTN_IMPLEMENTATIONS = ("sdpa", "flash_attention_3")


@dataclass(frozen=True)
class CriticConfig:
    """Configuration independent of policy, reward and world-model weights."""

    model_path: str | None = None
    num_bins: int = 2
    value_min: float = 0.0
    value_max: float = 1.0
    freeze_backbone: bool = False
    backbone_lr: float = 1e-5
    max_length: int = 1024
    image_pixels: int = 81920
    use_proprioception: bool = True
    #: Leading normalized policy-state dims appended to the critic features.
    state_dim: int | None = None
    #: Camera name -> prompt label, in prompt order.
    views: Mapping[str, str] | None = None
    #: The critic resizes each view to this (height, width), PIL bilinear.
    image_size: tuple[int, int] = (240, 320)
    #: One of VISION_ATTN_IMPLEMENTATIONS.
    vision_attn_implementation: str = "sdpa"
    #: The prompt also names the subtask the branch's reward window judges
    #: (the observation's ``subtask_descriptions``).
    subtask: bool = False
    #: Seed for a new value head. Defaults to the trainer's actor.seed.
    init_seed: int = 0

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> CriticConfig:
        """Validate explicit settings without importing CUDA or reading assets."""
        if not isinstance(value, Mapping):
            raise ValueError("actor.model.critic must be a mapping.")
        fields = dict(value)
        fields.pop("type", None)  # The registry already selected this backend.
        if fields.get("views") is not None:
            if not isinstance(fields["views"], Mapping) or not all(
                isinstance(k, str) and k and isinstance(v, str) and v.strip()
                for k, v in fields["views"].items()
            ):
                raise ValueError("critic.views must map camera names to labels.")
            fields["views"] = dict(fields["views"])
        if "image_size" in fields:
            size = tuple(fields["image_size"])
            if len(size) != 2 or not all(type(x) is int and x > 0 for x in size):
                raise ValueError("critic.image_size must be [height, width].")
            fields["image_size"] = size
        try:
            config = cls(**fields)
        except TypeError as exc:
            raise ValueError(f"Invalid actor.model.critic fields: {exc}") from exc
        if config.vision_attn_implementation not in VISION_ATTN_IMPLEMENTATIONS:
            raise ValueError(
                "critic.vision_attn_implementation must be one of "
                f"{VISION_ATTN_IMPLEMENTATIONS}."
            )
        if config.num_bins < 2 or not config.value_min < config.value_max:
            raise ValueError("critic requires num_bins >= 2 and value_min < value_max.")
        if not isinstance(config.model_path, str) or not config.model_path.strip():
            raise ValueError("qwen_distributional requires a local critic.model_path.")
        if not config.views:
            raise ValueError("qwen_distributional requires critic.views.")
        if config.use_proprioception and config.state_dim is None:
            raise ValueError(
                "qwen_distributional with use_proprioception requires critic.state_dim."
            )
        return config

    @property
    def proprioception_dim(self) -> int:
        """Width of the state appended to the critic features (0 without)."""
        return self.state_dim if self.use_proprioception else 0

    def validate_assets(self) -> Path:
        """Require a complete local multimodal Qwen3.5 model/processor directory."""
        root = Path(str(self.model_path)).expanduser().resolve()
        for name in (
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "preprocessor_config.json",
        ):
            if not (root / name).is_file():
                raise ValueError(f"Qwen critic requires local asset {root / name}.")
        config = json.loads((root / "config.json").read_text())
        if config.get("model_type") != "qwen3_5" or not isinstance(
            config.get("vision_config"), dict
        ):
            raise ValueError("Qwen critic requires a multimodal Qwen3.5 checkpoint.")
        index = root / "model.safetensors.index.json"
        if index.is_file():
            names = set(json.loads(index.read_text()).get("weight_map", {}).values())
            if not names or any(
                Path(name).name != name or not (root / name).is_file() for name in names
            ):
                raise ValueError(
                    "Qwen critic safetensors index has missing or invalid shards."
                )
        elif not (root / "model.safetensors").is_file():
            raise ValueError(
                "Qwen critic requires local safetensors weights; downloads are disabled."
            )
        return root


def get_critic_config(model_cfg: Any) -> CriticConfig:
    """Build the shared Qwen head for the widest normalized state in the run."""
    config = CriticConfig.from_mapping(model_cfg.critic)
    if "embodiments" in model_cfg and config.use_proprioception:
        config = replace(
            config,
            state_dim=max(
                int(sub.critic.state_dim) for sub in model_cfg.embodiments.values()
            ),
        )
    return config
