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

from __future__ import annotations

import re


def normalize_metadata_text(text: str) -> str:
    """Normalize metadata whitespace before prompt formatting and cache lookup."""

    if not isinstance(text, str):
        raise TypeError(f"metadata text must be str, got {type(text).__name__}")
    return re.sub(r"\s+", " ", text).strip()


def format_view_prompt(
    task_text: str, camera_description: str, sample_description: str = ""
) -> str:
    """Render the v2 per-view metadata prompt consumed by UMT5.

    Some otherwise valid robot episodes do not carry a language instruction.
    In that case the prompt remains factual and useful by containing only the
    camera metadata; no synthetic task label is invented.
    """

    task = normalize_metadata_text(task_text)
    camera = normalize_metadata_text(camera_description)
    sample = normalize_metadata_text(sample_description)
    if not camera:
        raise ValueError("camera_description must be non-empty")
    if sample:
        # Camera identity must survive tokenizer truncation even when a native
        # state/control schema has a long description. Legacy v2 stays exact.
        return f"Camera: {camera}\n" + format_state_prompt(task, sample)
    if task:
        return f"Task: {task}\nCamera: {camera}"
    return f"Camera: {camera}"


def format_state_prompt(task_text: str, sample_description: str) -> str:
    """Static robot/state/action metadata, never future numeric observations."""
    task = normalize_metadata_text(task_text)
    sample = normalize_metadata_text(sample_description)
    if not sample:
        raise ValueError("state prompts require a non-empty schema description")
    return (f"Task: {task}\n" if task else "") + f"Robot state and control: {sample}"
