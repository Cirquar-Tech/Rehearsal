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

"""Run a scoring protocol on a set of equivalent SGLang SRT endpoints."""

from __future__ import annotations

import threading
from typing import Any

import torch

from rehearsal.rewards.adapters import HfChatAdapter
from rehearsal.rewards.protocol import PromptSpec
from rehearsal.rewards.sglang.http import (
    SglangServerClient,
    check_server_prompt,
    server_urls,
)


class SglangRewardExecutor(SglangServerClient):
    """Validate every endpoint once before any scoring request can run.

    Multiple reward micro-batches may arrive concurrently. Only the first
    probe holds the validation lock during I/O. A failed probe never marks
    this protocol ready, even if some of the servers passed.
    """

    def __init__(
        self,
        cfg: Any,
        *,
        prompt: PromptSpec,
        adapter: HfChatAdapter,
    ) -> None:
        options = cfg["server"]["options"]
        super().__init__(
            server_urls(cfg),
            render=lambda messages: adapter.render(prompt, messages),
            timeout=float(options["timeout_seconds"]),
            max_concurrency=int(cfg["inference_micro_batch_size"]),
        )
        self._adapter = adapter
        self._prompt = prompt
        self._verified = False
        self._verification_lock = threading.Lock()

    def _verify(self, messages: list[list[dict]]) -> None:
        with self._verification_lock:
            if not self._verified:
                check_server_prompt(self, self._adapter, self._prompt, messages[0])
                self._verified = True

    def next_token_logprobs(
        self, messages: list[list[dict]], token_ids: list[int]
    ) -> torch.Tensor:
        self._verify(messages)
        return super().next_token_logprobs(messages, token_ids)

    def generate(
        self, messages: list[list[dict]], eos_token_ids: list[int], max_new_tokens: int
    ) -> list[dict[str, Any]]:
        self._verify(messages)
        return super().generate(messages, eos_token_ids, max_new_tokens)
