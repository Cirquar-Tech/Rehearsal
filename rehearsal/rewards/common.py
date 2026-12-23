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

"""Configuration and processor helpers shared by SRT reward scorers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from omegaconf import OmegaConf


def plain_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if OmegaConf.is_config(value):
        return dict(OmegaConf.to_container(value, resolve=True) or {})
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError(f"Expected a mapping, got {type(value)!r}.")


def model_path(cfg: Any) -> str:
    """The checkpoint directory of ``reward_model.model``."""
    return str(cfg["model"]["path"])


def processor_class() -> Any:
    """Transformers' ``AutoProcessor``: the checkpoint names its own class."""
    from transformers import AutoProcessor

    return AutoProcessor


def load_processor(cfg: Any, **kwargs: Any) -> Any:
    """The checkpoint's own processor (tokenizer and chat template), any model."""
    processor = processor_class().from_pretrained(
        model_path(cfg), local_files_only=True, trust_remote_code=False, **kwargs
    )
    if getattr(processor, "tokenizer", None) is None:
        raise TypeError("The reward model processor must expose a tokenizer.")
    processor.tokenizer.padding_side = "left"
    return processor
