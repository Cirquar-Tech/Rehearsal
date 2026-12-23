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

"""Rubric reward over windows of consecutive observations, driven by a protocol file.

A window starts at a branch's actual anchor observation and continues through
the observations the world model generates for that branch, chunk after
chunk. When it holds ``window.observations`` observations it is rendered with
the protocol's prompt, judged, parsed and turned into a reward on the last
step of that chunk (with ``reward_model.normalize_reward``, divided by the
rubric's full-marks reward). The window travels with the branch in its next context, so
branches never share history.

An answer that does not follow the protocol (it fails to parse, or stops at
the token limit) becomes no reward: the branch is marked invalid
(``WorldRewardOutput.valid``), training ignores it, and the run log keeps the
generated text.

Each window's rubric and goal come from its anchor
(``WorldModelContext.metadata[SUBTASK]``, ``{"key", "goal"}``). An embodiment
subclass declares its cameras and reads its rubric file. Only the protocol's
camera views enter the window.
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar

import torch
from PIL import Image

from rehearsal.core.observation import IMAGES
from rehearsal.core.reward import (
    FULL_MARKS,
    REWARD_STATE,
    RewardModelRequest,
    WorldRewardOutput,
)
from rehearsal.core.world_model_io import ROLLOUT_CHUNK_INDEX, index_nested
from rehearsal.data.anchors import SUBTASK
from rehearsal.rewards.rubric import RubricRewardModel
from rehearsal.rewards.rubric_spec import (
    RubricProtocol,
    best_reward,
    load_protocol,
    parse_response,
    render_messages,
)

_LOGGER = logging.getLogger(__name__)


class WindowRubricRewardModel(RubricRewardModel):
    """Judge complete windows with the rubric protocol of ``reward_model.protocol``."""

    #: Cameras this embodiment's observations can hold.
    cameras: ClassVar[tuple[str, ...]] = ()

    def __init__(self, cfg: Any) -> None:
        self.protocol = self.check_protocol(cfg)
        self.images_per_prompt = self.protocol.images_per_prompt
        self.image_spec = self.protocol.images
        self.prompt_spec = self.protocol.prompt
        super().__init__(cfg)
        #: Each rubric's full-marks reward, the divisor of a normalized reward.
        self.best_rewards = (
            {
                key: best_reward(self.protocol, rubric, self.soft_weight)
                for key, rubric in self.rubrics.items()
            }
            if cfg["normalize_reward"]
            else None
        )

    @classmethod
    def check_protocol(cls, cfg: Any) -> RubricProtocol:
        """Load the protocol and require this embodiment to supply it."""
        protocol = load_protocol(cfg["protocol"])
        unknown = sorted(set(protocol.cameras) - set(cls.cameras))
        if unknown:
            raise ValueError(
                f"Rubric protocol {protocol.name} uses cameras {unknown}; "
                f"this embodiment has {list(cls.cameras)}."
            )
        return protocol

    def window_observation(self, observation: dict) -> dict:
        """Select the protocol's views before copying any batch rows."""
        return {
            IMAGES: {key: observation[IMAGES][key] for key in self.protocol.cameras}
        }

    def prompt_images(self, observation: dict) -> list[Image.Image]:
        """One observation's images, prepared as the protocol says."""
        return self.image_spec.observation_images(
            [observation[IMAGES][key].numpy() for key in self.protocol.cameras]
        )

    def request_metadata(
        self,
        *,
        current_obs: dict,
        actions: Any,
        output: Any,
        contexts: list,
        scoring_indices: list[int],
    ) -> dict:
        """Extend each branch's window by this chunk; carry a partial one on."""
        del actions
        windows, selections = [], []
        chunks = self.protocol.window_length // len(output.observations)
        for index in scoring_indices:
            context = contexts[index]
            chunk = context.metadata.get(ROLLOUT_CHUNK_INDEX, 0)
            complete = chunk == chunks - 1
            # O0 is the recorded anchor. The final prediction is the next
            # policy state, outside the window, so never copy it for scoring.
            frames = output.observations[:-1] if complete else output.observations
            if chunk == 0:
                frames = [current_obs, *frames]
                window = []
            else:
                window = context.metadata[REWARD_STATE].copy()
            window.extend(
                index_nested(self.window_observation(obs), index, keepdim=False)
                for obs in frames
            )
            metadata = output.next_contexts[index].metadata
            if complete:
                metadata.pop(REWARD_STATE, None)
            else:
                metadata[REWARD_STATE] = window
            windows.append(window if complete else None)
            selections.append(context.metadata[SUBTASK])
        return {"rubric_windows": windows, "rubric_selections": selections}

    def _pending_result(self) -> dict:
        return {
            "scored": False,
            "parsing_status": "pending_window",
            "weighted_reward": 0.0,
            "protocol": self.protocol.name,
            "observation_count": 0,
        }

    def _messages(self, instruction: str, window: list[dict], selection: dict) -> list:
        """The chat of one complete window, its images prepared for the model."""
        groups = [self.adapter.fit_images(self.prompt_images(obs)) for obs in window]
        return render_messages(
            self.protocol,
            instruction=instruction,
            rubric=self.rubrics[selection["key"]],
            images=groups,
            goal=selection["goal"],
            subtask_fields={
                name: selection[name]
                for name in ("hands", "object")
                if name in selection
            },
        )

    @torch.no_grad()
    def score(self, request: RewardModelRequest) -> WorldRewardOutput:
        windows = request.metadata["rubric_windows"]
        selections = request.metadata["rubric_selections"]
        batch = len(windows)
        rewards = torch.zeros((batch, request.actions.shape[1]), dtype=torch.float32)
        results = [self._pending_result() for _ in range(batch)]
        valid = torch.ones(batch, dtype=torch.bool)
        active = [i for i, window in enumerate(windows) if window is not None]
        for start in range(0, len(active), self.inference_micro_batch_size):
            indices = active[start : start + self.inference_micro_batch_size]
            generations = self._generate_batch(
                [
                    self._messages(
                        request.task_descriptions[index],
                        windows[index],
                        selections[index],
                    )
                    for index in indices
                ]
            )
            for index, generation in zip(indices, generations, strict=True):
                key = selections[index]["key"]
                try:
                    if generation.reached_token_limit:
                        raise ValueError("the answer stopped at the token limit")
                    result = parse_response(
                        self.protocol,
                        generation.response,
                        self.rubrics[key],
                        self.soft_weight,
                    )
                except ValueError as exc:
                    # A failed answer never becomes a reward: training ignores
                    # the branch. The log keeps the generated text for
                    # diagnosis without logging the prompt or images.
                    _LOGGER.warning(
                        "Rubric reward invalid output for %s, batch_index=%d, "
                        "ignored: %s; generated_response=%r",
                        key,
                        index,
                        exc,
                        generation.response,
                    )
                    valid[index] = False
                    results[index] = {
                        "scored": False,
                        "parsing_status": "invalid_output",
                        "error": str(exc),
                        "weighted_reward": 0.0,
                        "protocol": self.protocol.name,
                        "observation_count": self.protocol.window_length,
                        "generated_token_count": generation.token_count,
                        "generated_response": generation.response,
                    }
                    continue
                result.update(
                    protocol=self.protocol.name,
                    observation_count=self.protocol.window_length,
                    generated_token_count=generation.token_count,
                )
                reward = result["weighted_reward"]
                if self.best_rewards is not None:
                    reward = reward / self.best_rewards[key]
                    result["normalized_reward"] = reward
                results[index] = result
                rewards[index, -1] = reward
        scored = self.protocol.window_length if active else 0
        # A window that is not complete yet is judged by a later chunk.
        pending = torch.tensor([window is None for window in windows], dtype=torch.bool)
        return WorldRewardOutput(
            rewards=rewards,
            terminations=torch.zeros_like(rewards, dtype=torch.bool),
            metrics={
                "rubric_window_count": len(active),
                "rubric_invalid_window_count": int((~valid).sum()),
                "scored_frame_count": len(active) * self.protocol.window_length,
            },
            aux={
                "rubric_results": results,
                FULL_MARKS: [result.get("full_marks") for result in results],
                "scored_frame_count": scored,
            },
            valid=valid,
            pending=pending,
        )
