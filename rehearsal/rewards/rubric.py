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

"""Frozen rubric reward model; protocols supply prompts and scoring, SGLang servers run it."""

from __future__ import annotations

import math
from abc import abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rehearsal.core.reward import RewardSpec, SRTSpec
from rehearsal.rewards.config import normalize_srt_cfg, with_server_urls
from rehearsal.rewards.protocol import resolve_protocol_path
from rehearsal.rewards.rubric_protocol import validate_soft_weight
from rehearsal.rewards.rubric_spec import load_protocol
from rehearsal.rewards.scoring import ScoringModel


@dataclass(frozen=True)
class RubricGeneration:
    """A generated suffix; prompt construction and scoring remain backend-neutral."""

    response: str
    token_count: int
    reached_token_limit: bool
    metadata: dict[str, Any] = field(default_factory=dict)


class RubricRewardModel(ScoringModel):
    """Score with a frozen rubric reward model served by SGLang reward servers.

    A subclass decides how many images one prompt carries, how task rubrics are
    read, and how a request becomes prompts and rewards; see
    :class:`rehearsal.rewards.window_rubric.WindowRubricRewardModel`.
    """

    #: Images in one prompt, fixed by the protocol the reward model was trained on.
    images_per_prompt: int
    #: How the protocol prepares images (:class:`rehearsal.rewards.protocol.ImageSpec`).
    image_spec: Any
    #: How the protocol prompts (:class:`rehearsal.rewards.protocol.PromptSpec`).
    prompt_spec: Any

    def __init__(self, cfg: Any) -> None:
        self.soft_weight = validate_soft_weight(cfg["soft_weight"])
        self.max_new_tokens = int(cfg["max_new_tokens"])
        self.rubrics_path = str(Path(cfg["rubrics_path"]).expanduser())
        self.rubrics = self._load_rubrics(self.rubrics_path)
        super().__init__(
            cfg,
            prompt=self.prompt_spec,
            images=self.image_spec,
        )

    @abstractmethod
    def _load_rubrics(self, path: str) -> dict:
        """Read the protocol's task rubrics before loading any weights."""

    def _configure_answers(self) -> None:
        self.eos_token_ids = self.adapter.eos_token_ids()

    def _generate_batch(self, messages: list[list[dict]]) -> list[RubricGeneration]:
        """Greedy answers to chats whose images are already prepared."""
        # A prompt plus max_new_tokens beyond max_length fails in the server;
        # a generation cut at the limit finishes with "length" and is rejected
        # by the caller.
        completions = self.executor.generate(
            messages, self.eos_token_ids, self.max_new_tokens
        )
        generations = []
        for output in completions:
            token_ids = output["token_ids"]
            reason = output["finish_reason"]
            response = self.adapter.decode(token_ids)
            generations.append(
                RubricGeneration(
                    response=response,
                    token_count=len(token_ids),
                    reached_token_limit=reason == "length",
                    metadata={
                        "finish_reason": reason,
                        "generated_token_count": len(token_ids),
                    },
                )
            )
        return generations

    @abstractmethod
    def score(self, request):
        """Build the protocol's prompts, generate, and return validated rewards."""


class RubricBackend:
    """An embodiment supplies the data for each scoring window."""

    def normalize(self, cfg: Any) -> None:
        from rehearsal.embodiments import embodiment_for_cfg

        normalize_srt_cfg(
            cfg,
            keys={
                "protocol",
                "rubrics_path",
                "soft_weight",
                "normalize_reward",
                "max_new_tokens",
            },
        )
        reward = cfg.reward_model
        # A bundled protocol name or a protocol file; stored as the resolved file.
        reward.protocol = str(resolve_protocol_path(reward.protocol))
        if (
            type(reward.soft_weight) not in (int, float)
            or not math.isfinite(reward.soft_weight)
            or reward.soft_weight < 0
        ):
            raise ValueError("reward_model.soft_weight must be finite and nonnegative.")
        reward.soft_weight = float(reward.soft_weight)
        if type(reward.normalize_reward) is not bool:
            raise ValueError("reward_model.normalize_reward must be true or false.")
        if reward.normalize_reward:
            aggregation = load_protocol(reward.protocol).aggregation
            if aggregation not in ("weighted_sum", "normalized_mean"):
                raise ValueError(
                    "reward_model.normalize_reward divides by the full-marks reward, "
                    "the highest reward of weighted_sum and normalized_mean only; "
                    f"{reward.protocol} aggregates by {aggregation}."
                )
        if type(reward.max_new_tokens) is not int or reward.max_new_tokens < 1:
            raise ValueError("reward_model.max_new_tokens must be a positive integer.")
        if reward.max_new_tokens >= reward.max_length:
            raise ValueError("reward_model.max_length must exceed max_new_tokens.")
        model = reward.model
        model.path = str(Path(model.path).expanduser().resolve())
        if not (Path(model.path) / "config.json").is_file():
            raise ValueError(
                "reward_model.model.path must contain a local checkpoint config.json."
            )
        definitions = reward.rubrics_path
        if not isinstance(definitions, str) or not definitions.strip():
            raise ValueError("reward_model.rubrics_path must name a local rubric file.")
        reward.rubrics_path = str(Path(definitions).expanduser().resolve())
        # The embodiment checks that it supplies the protocol's windows and that
        # the rubrics cover the selected data.
        embodiment_for_cfg(cfg).validate_rubric_reward(cfg)

    def spec(self, cfg: Any) -> RewardSpec:
        protocol = load_protocol(cfg.reward_model.protocol)
        # With negative criterion weights, every criterion at its best score
        # can yield less than the maximum under weighted_mean.
        return RewardSpec(
            cameras=protocol.cameras,
            full_marks="reported"
            if protocol.aggregation == "weighted_mean"
            else "maximum",
            srt=SRTSpec(
                protocol.images_per_prompt, protocol.images.engine_processor_kwargs
            ),
        )

    def build(self, cfg: Any, *, urls: tuple[str, ...]) -> RubricRewardModel:
        from rehearsal.embodiments import embodiment_for_cfg

        model = embodiment_for_cfg(cfg).rubric_reward_class()
        return model(with_server_urls(cfg, urls))
