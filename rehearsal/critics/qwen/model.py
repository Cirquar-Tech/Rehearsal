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

"""Independent Qwen3.5-0.8B critic with tensor-only PPO replay inputs."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import nullcontext
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn

from rehearsal.core.critic import BaseCritic
from rehearsal.core.observation import (
    EMBODIMENTS,
    SUBTASK_DESCRIPTIONS,
    camera_images,
    scatter,
    select_rows,
)
from rehearsal.critics.qwen.config import CriticConfig
from rehearsal.policies.modules.attention import use_default_sdpa_kernels
from rehearsal.policies.modules.distributional_value_head import (
    DistributionalValueHead,
)
from rehearsal.utils.seeding import isolated_seed

_TOKEN_FIELDS = ("input_ids", "attention_mask", "mm_token_type_ids")


def _pad_axis(tensor: torch.Tensor, axis: int, size: int) -> torch.Tensor:
    """``tensor`` zero-padded along ``axis`` to ``size``."""
    shape = list(tensor.shape)
    shape[axis] = size - shape[axis]
    return torch.cat((tensor, tensor.new_zeros(shape)), dim=axis)


class QwenDistributionalCritic(BaseCritic):
    """Predict a return distribution from current RGB, instruction and state.

    Each embodiment supplies its own views and state. Mixed batches pad
    stored rows to the maximum number of views and the widest state.
    The backbone receives only the views present in each row.
    """

    #: The views of the embodiment with the most, in a run over several;
    #: ``None`` when every row has the configured views.
    max_views: int | None = None

    def __init__(self, config: CriticConfig, backbone: nn.Module, processor: Any):
        super().__init__()
        self.critic_config = config
        self.embodiments: Mapping[str, CriticConfig] = {}
        self.backbone = backbone
        self.processor = processor
        hidden_size = backbone.config.text_config.hidden_size
        # Keep the original head initialization independent of any random
        # draws made while loading the backbone.
        with isolated_seed(config.init_seed):
            self.value_head = DistributionalValueHead(
                hidden_size + config.proprioception_dim,
                config.num_bins,
                config.value_min,
                config.value_max,
            )
        self.backbone.requires_grad_(not config.freeze_backbone)
        self.train(self.training)

    @property
    def needs_normalized_state(self) -> bool:
        return self.critic_config.use_proprioception

    def set_embodiments(self, configs: Mapping[str, CriticConfig]) -> None:
        """Share a replay layout across the configured camera and state widths."""
        self.embodiments = configs
        self.max_views = max((len(cfg.views) for cfg in configs.values()), default=None)

    def shard_units(self) -> list[nn.Module]:
        return [self.backbone, self.value_head]

    def gradient_checkpointing_enable(self) -> None:
        if not self.critic_config.freeze_backbone:
            self.backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

    def gradient_checkpointing_disable(self) -> None:
        self.backbone.gradient_checkpointing_disable()

    @classmethod
    def from_local_checkpoint(
        cls, config: CriticConfig, dtype: torch.dtype = torch.bfloat16
    ) -> QwenDistributionalCritic:
        """Load only local pretrained backbone weights, with strict load checks.

        Args:
            config: The critic configuration; names the local checkpoint.
            dtype: Backbone parameter dtype; the pi0.5 policy builds it in
                float32 (FP32 master weights, bf16 autocast compute).
        """
        from transformers import AutoProcessor, Qwen3_5Model

        root = config.validate_assets()
        processor = AutoProcessor.from_pretrained(
            root, local_files_only=True, trust_remote_code=False
        )
        if processor.tokenizer.pad_token_id is None:
            raise ValueError("Qwen critic tokenizer must define a padding token.")
        backbone, loading = Qwen3_5Model.from_pretrained(
            root,
            local_files_only=True,
            trust_remote_code=False,
            dtype=dtype,
            attn_implementation="sdpa",
            output_loading_info=True,
        )
        if any(
            loading.get(key)
            for key in (
                "missing_keys",
                "unexpected_keys",
                "mismatched_keys",
                "error_msgs",
            )
        ):
            raise ValueError(
                f"Qwen critic backbone checkpoint is incompatible: {loading}"
            )
        from rehearsal.critics.qwen.fsdp import (
            adapt_qwen_vision,
            use_vision_attention,
        )

        adapt_qwen_vision(backbone)
        use_vision_attention(backbone, config.vision_attn_implementation)
        return cls(config, backbone, processor)

    def train(self, mode: bool = True) -> QwenDistributionalCritic:
        """Keep a frozen feature extractor deterministic in training mode."""
        super().train(mode)
        if self.critic_config.freeze_backbone:
            self.backbone.eval()
        return self

    def prepare_inputs(
        self,
        observations: dict[str, Any],
        normalized_state: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        """Prepare fixed-shape replay tensors in the original observation order."""
        if not self.embodiments:
            return self._prepare_inputs(observations, normalized_state)[0]
        return scatter(
            list(self._mixed_groups(observations, normalized_state)),
            len(observations[EMBODIMENTS]),
        )

    def _mixed_groups(
        self,
        observations: dict[str, Any],
        normalized_state: torch.Tensor | None,
    ) -> Iterator[tuple[torch.Tensor, dict[str, torch.Tensor]]]:
        """Encode each embodiment with its own views, padding only for storage."""
        groups = {}
        for index, name in enumerate(observations[EMBODIMENTS]):
            groups.setdefault(name, []).append(index)
        for name, indices in groups.items():
            rows = torch.tensor(indices)
            tensors = self._prepare_inputs(
                select_rows(observations, rows),
                normalized_state[rows] if normalized_state is not None else None,
                config=self.embodiments[name],
            )[0]
            views = tensors["image_grid_thw"].shape[1]
            patches = tensors["pixel_values"].shape[1] // views
            tensors["image_grid_thw"] = _pad_axis(
                tensors["image_grid_thw"], 1, self.max_views
            )
            tensors["pixel_values"] = _pad_axis(
                tensors["pixel_values"], 1, self.max_views * patches
            )
            tensors["state"] = _pad_axis(
                tensors["state"], 1, self.critic_config.proprioception_dim
            )
            yield rows, tensors

    def _prepare_inputs(
        self,
        observations: dict[str, Any],
        normalized_state: torch.Tensor | None,
        config: CriticConfig | None = None,
    ) -> tuple[dict[str, torch.Tensor], list[str], list[list[Image.Image]]]:
        """Encode the configured current views, without future observations.

        ``observations`` is the shared observation (``images`` by camera name,
        ``task_descriptions``); the critic resizes its own copies.

        Every stored field has a leading sample dimension and fixed remaining
        dimensions, so the existing rollout stacking/shuffling protocol applies.
        The exact Qwen tokenization is saved instead of reusing OpenPI tokens.
        """
        config = self.critic_config if config is None else config
        prompts = observations["task_descriptions"]
        subtasks = (
            observations[SUBTASK_DESCRIPTIONS]
            if config.subtask
            else [None] * len(prompts)
        )
        views = dict(config.views or {})
        height, width = config.image_size
        cameras = []
        for tensor in camera_images(observations, views):
            tensor = torch.as_tensor(tensor).detach().cpu()
            if tuple(tensor.shape[1:3]) != (height, width):
                tensor = torch.from_numpy(
                    np.stack(
                        [
                            np.asarray(
                                Image.fromarray(row).resize(
                                    (width, height), Image.Resampling.BILINEAR
                                ),
                                dtype=np.uint8,
                            )
                            for row in tensor.numpy()
                        ]
                    )
                )
            cameras.append(tensor)
        state = (
            torch.as_tensor(normalized_state).detach().cpu().float()
            if config.use_proprioception
            else torch.empty(len(prompts), 0)
        )
        state_dim = config.proprioception_dim
        pad_token_id = self.processor.tokenizer.pad_token_id
        samples = []
        texts, image_groups = [], []
        for index, (instruction, subtask) in enumerate(
            zip(prompts, subtasks, strict=True)
        ):
            content = []
            for name in views.values():
                content.extend(
                    [{"type": "text", "text": name + ":"}, {"type": "image"}]
                )
            task = f"Task: {instruction}\n"
            if subtask is not None:
                task += f"Subtask: {subtask}\n"
            content.append(
                {
                    "type": "text",
                    "text": f"{task}Estimate the expected discounted return from the current observation.",
                }
            )
            text = self.processor.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )
            images = [
                Image.fromarray(np.asarray(camera[index]).copy()) for camera in cameras
            ]
            texts.append(text)
            image_groups.append(images)
            encoded = self.processor(
                text=[text],
                images=images,
                return_tensors="pt",
                padding=False,
                truncation=False,
                images_kwargs={
                    "size": {
                        "shortest_edge": config.image_pixels,
                        "longest_edge": config.image_pixels,
                    }
                },
            )
            length = encoded["input_ids"].shape[-1]
            if length > config.max_length:
                raise ValueError(
                    f"Qwen critic input has {length} tokens, exceeding max_length={config.max_length}; truncation is forbidden."
                )
            item = {}
            # mm_token_type_ids only comes from processors that return it.
            for key in (key for key in _TOKEN_FIELDS if key in encoded):
                data = encoded[key][0].detach().cpu().long()
                padded = torch.full(
                    (config.max_length,),
                    pad_token_id if key == "input_ids" else 0,
                    dtype=torch.long,
                )
                padded[:length] = data
                item[key] = padded
            item["image_grid_thw"] = encoded["image_grid_thw"].detach().cpu().long()
            item["pixel_values"] = (
                encoded["pixel_values"].detach().cpu().to(torch.bfloat16)
            )
            item["state"] = state[index, :state_dim].clone()
            samples.append(item)
        tensors = {
            key: torch.stack([sample[key] for sample in samples]).contiguous()
            for key in samples[0]
        }
        return tensors, texts, image_groups

    @torch.no_grad()
    def predict(
        self,
        observations: dict[str, Any],
        normalized_state: torch.Tensor | None,
        *,
        store_inputs: bool = True,
    ) -> tuple[dict[str, torch.Tensor] | None, dict[str, torch.Tensor]]:
        """Score each embodiment separately on rollout. Replay can mix their rows."""
        if not self.embodiments:
            return super().predict(
                observations, normalized_state, store_inputs=store_inputs
            )
        count = len(observations[EMBODIMENTS])
        inputs, values = [], []
        for rows, fields in self._mixed_groups(observations, normalized_state):
            values.append((rows, self(fields)["values"]))
            if store_inputs:
                inputs.append((rows, fields))
        stored = scatter(inputs, count) if store_inputs else None
        return stored, {"values": scatter(values, count)}

    def forward(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Read the last valid input token and return logits plus scalar value."""
        parameter = next(self.backbone.parameters())
        device = parameter.device
        use_default_sdpa_kernels(device)
        data = {key: value.to(device) for key, value in inputs.items()}
        mask = data["attention_mask"].bool()
        state = data.pop("state")
        if self.max_views is None:
            data["pixel_values"] = (
                data["pixel_values"].flatten(0, 1).to(parameter.dtype)
            )
            data["image_grid_thw"] = data["image_grid_thw"].reshape(-1, 3)
        else:
            # Each row's own views and their patches, row after row.
            grids = data["image_grid_thw"]
            patches = grids.prod(-1).sum(-1)
            rows = torch.arange(data["pixel_values"].shape[1], device=device)
            data["pixel_values"] = data["pixel_values"][
                rows[None] < patches[:, None]
            ].to(parameter.dtype)
            data["image_grid_thw"] = grids[grids.prod(-1) > 0]
        context = (
            torch.no_grad() if self.critic_config.freeze_backbone else nullcontext()
        )
        with context, torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            hidden = self.backbone(
                **data, use_cache=False, return_dict=True
            ).last_hidden_state
        positions = torch.arange(mask.shape[-1], device=device).expand_as(mask)
        last = positions.masked_fill(~mask, -1).max(dim=-1).values
        features = hidden[torch.arange(hidden.shape[0], device=device), last].float()
        if self.critic_config.use_proprioception:
            features = torch.cat((features, state.float()), dim=-1)
        return self.value_head(features)
