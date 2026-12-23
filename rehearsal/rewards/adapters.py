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

"""The reward checkpoint's own processor, seen from the training process.

This side loads the checkpoint's processor to render each chat with its chat
template, prepare images as the protocol says, encode answer tokens, decode
generations, and check that the reward server tokenizes a prompt as the
processor does. Any checkpoint whose processor has a chat template
works without code here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rehearsal.rewards.common import load_processor, model_path
from rehearsal.rewards.protocol import ImageSpec, PromptSpec


class HfChatAdapter:
    """The checkpoint's own processor, chat template and tokenizer."""

    def __init__(self, cfg: Any, images: ImageSpec) -> None:
        self.images = images
        self.checkpoint = model_path(cfg)
        self.processor = load_processor(cfg, **images.load_kwargs)

    @property
    def tokenizer(self) -> Any:
        return self.processor.tokenizer

    def render(self, prompt: PromptSpec, messages: list[dict]) -> str:
        """The chat text the processor renders; the server receives this text."""
        return prompt.render(self.processor, messages)

    def fit_images(self, images: list[Any]) -> list[Any]:
        """Prepared images as training saw them (see ``images.fit``)."""
        return self.images.fit_images(self.processor, images)

    @property
    def engine_processor_kwargs(self) -> dict:
        return self.images.engine_processor_kwargs

    def token_ids(self, text: str) -> list[int]:
        """``text`` encoded without special tokens."""
        token_ids = self.tokenizer(text, add_special_tokens=False).input_ids
        if not token_ids:
            raise ValueError(f"Answer {text!r} tokenized to an empty sequence.")
        return [int(token_id) for token_id in token_ids]

    def eos_token_ids(self) -> list[int]:
        """The checkpoint's generation EOS IDs, as Transformers.generate uses them."""
        value = None
        for name in ("generation_config.json", "config.json"):
            path = Path(self.checkpoint) / name
            if not path.is_file():
                continue
            data = json.loads(path.read_text())
            value = data.get("eos_token_id")
            if value is None:
                value = data.get("text_config", {}).get("eos_token_id")
            if value is not None:
                break
        if value is None:
            value = getattr(self.tokenizer, "eos_token_id", None)
        values = value if isinstance(value, list) else [value]
        if not values or any(type(item) is not int or item < 0 for item in values):
            raise ValueError("The reward checkpoint must define valid EOS token IDs.")
        return list(dict.fromkeys(values))

    def decode(self, token_ids: list[int]) -> str:
        return self.tokenizer.decode(
            token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
