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

"""Small CPU fixtures for the optional Qwen critic's real integration paths."""

import json
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from rehearsal.critics.qwen.config import CriticConfig
from rehearsal.critics.qwen.model import (
    QwenDistributionalCritic,
)


def local_qwen_assets(root):
    """Write metadata stubs; these never stand in for a loadable checkpoint."""
    root.mkdir()
    for name in ("tokenizer.json", "tokenizer_config.json", "preprocessor_config.json"):
        (root / name).write_text("{}")
    (root / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5",
                "text_config": {"hidden_size": 1024, "num_hidden_layers": 24},
                "vision_config": {},
            }
        )
    )
    (root / "model.safetensors").write_bytes(b"metadata fixture only")
    return str(root)


class TinyProcessor:
    """Encode view colors and prompt lengths so sample alignment is observable."""

    def __init__(self):
        self.tokenizer = SimpleNamespace(pad_token_id=0)
        self.messages = []
        self.views = []
        self.length = None

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == {
            "tokenize": False,
            "add_generation_prompt": False,
            "enable_thinking": False,
        }
        self.messages.append(messages)
        return messages[0]["content"][-1]["text"]

    def __call__(self, *, text, images, **kwargs):
        assert kwargs["truncation"] is False
        assert kwargs["padding"] is False
        colors = torch.tensor(np.stack([np.array(img)[0, 0] for img in images])).float()
        self.views.append(colors)
        length = self.length or (4 + len(text[0]) % 3)
        return {
            "input_ids": torch.arange(1, length + 1)[None],
            "attention_mask": torch.ones(1, length, dtype=torch.long),
            "mm_token_type_ids": torch.zeros(1, length, dtype=torch.long),
            "image_grid_thw": torch.ones(3, 3, dtype=torch.long),
            "pixel_values": colors,
        }


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=8))
        self.embedding = nn.Embedding(32, 8)
        self.vision = nn.Linear(3, 8)
        self.received = None

    def forward(self, input_ids, pixel_values, **kwargs):
        assert kwargs["use_cache"] is False
        assert kwargs["return_dict"] is True
        self.received = kwargs
        visual = self.vision(pixel_values.float().reshape(-1, 3, 3).mean(1) / 255)
        return SimpleNamespace(
            last_hidden_state=self.embedding(input_ids) + visual[:, None]
        )


#: The realworld cameras and their prompt labels, in prompt order.
VIEWS = {
    "head": "Head camera",
    "left_wrist": "Left wrist camera",
    "right_wrist": "Right wrist camera",
}


def critic(*, freeze=True, bins=5, proprio=True, views=None, state_dim=14):
    return QwenDistributionalCritic(
        CriticConfig(
            model_path="/your/path/qwen",
            num_bins=bins,
            max_length=12,
            freeze_backbone=freeze,
            use_proprioception=proprio,
            state_dim=state_dim,
            views=dict(views or VIEWS),
        ),
        TinyBackbone(),
        TinyProcessor(),
    )


def observations(batch=2, *, size=(240, 320)):
    """The shared observation: named cameras, native states, instructions.

    Each camera is uniform per sample (head 20*i, left_wrist +1, right_wrist +2)
    at ``size``, so any bilinear resize keeps the fake processor's colours.
    """
    height, width = size
    head = torch.zeros(batch, height, width, 3, dtype=torch.uint8)
    head[:, :, :, 0] = torch.arange(1, batch + 1)[:, None, None] * 20
    return {
        "images": {"head": head, "left_wrist": head + 1, "right_wrist": head + 2},
        "states": torch.arange(batch * 14).reshape(batch, 14).float() / 100,
        "task_descriptions": [f"Move object {i}." for i in range(batch)],
    }
