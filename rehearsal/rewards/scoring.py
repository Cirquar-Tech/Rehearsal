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

"""Shared lifecycle of frozen reward scorers.

Scorers own their protocol, including answer tokens, prompt preparation,
episode flags and score aggregation. The executor owns inference and checks
the serving endpoints against the processor for that protocol.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import Any

from rehearsal.core.reward import BaseRewardModel
from rehearsal.rewards.adapters import HfChatAdapter
from rehearsal.rewards.protocol import ImageSpec, PromptSpec
from rehearsal.rewards.sglang.executor import SglangRewardExecutor


class ScoringModel(BaseRewardModel):
    """A frozen scorer with one protocol and one set of serving endpoints."""

    def __init__(
        self,
        cfg: Any,
        *,
        prompt: PromptSpec,
        images: ImageSpec,
    ) -> None:
        super().__init__()
        self.inference_micro_batch_size = int(cfg["inference_micro_batch_size"])
        self.adapter = HfChatAdapter(cfg, images)
        self.processor = self.adapter.processor
        self._configure_answers()
        self.executor = SglangRewardExecutor(cfg, prompt=prompt, adapter=self.adapter)
        self.requires_grad_(False)
        self.eval()

    @abstractmethod
    def _configure_answers(self) -> None:
        """Resolve the protocol's answer tokens before acquiring a client."""

    def train(self, mode: bool = True) -> ScoringModel:
        """These models remain frozen when a parent module enters training."""
        return super().train(False)

    def consume_timing(self) -> dict[str, float]:
        return self.executor.consume_timing()

    def close(self) -> None:
        self.executor.close()
