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

"""Sparse success reward model: one success probability per imagined frame.

The protocol file (``reward_model.protocol``, ``type: sparse``) states what
the trained model was shown and how it answers: its prompt, cameras, image
preparation, answer tokens, which frames are scored and whether a success
ends the chunk. Model-agnostic: ``reward_model.model`` names any checkpoint
whose processor has a chat template.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from PIL import Image

from rehearsal.core.observation import camera_images
from rehearsal.core.reward import (
    RewardModelRequest,
    RewardSpec,
    SRTSpec,
    WorldRewardOutput,
)
from rehearsal.rewards.config import normalize_srt_cfg, with_server_urls
from rehearsal.rewards.protocol import (
    ImageSpec,
    PromptSpec,
    read_protocol,
    resolve_protocol_path,
)
from rehearsal.rewards.rubric_spec import template_fields
from rehearsal.rewards.scoring import ScoringModel

FRAMES = ("all", "last")


@dataclass(frozen=True)
class SparseProtocol:
    """A ``type: sparse`` protocol file (see :mod:`rehearsal.rewards.protocol`).

    The user template's only field is ``{instruction}``. The answer is read
    from the next-token scores of its two tokens, never generated.
    """

    name: str
    path: str
    prompt: PromptSpec
    images: ImageSpec
    positive: str
    negative: str
    #: ``all``: every generated frame of a chunk; ``last``: its final frame.
    frames: str
    terminate_on_success: bool


def load_sparse_protocol(value: Any) -> SparseProtocol:
    """Read one sparse protocol file (a bundled name or a path)."""
    path, data = read_protocol(value, "sparse")
    prompt = PromptSpec.parse(data["prompt"])
    if template_fields(prompt.user) != {"instruction"} or prompt.system is not None:
        raise ValueError(
            f"Sparse protocol {path.stem}: prompt.user must use exactly "
            "{instruction}, and there is no system turn."
        )
    images = ImageSpec.parse(data["images"])
    answer = data["answer"]
    tokens = answer.get("tokens") or {}
    if (
        answer.get("format") != "token_choice"
        or answer.get("score") != "softmax"
        or set(tokens) != {"positive", "negative"}
        or not all(isinstance(value, str) and value for value in tokens.values())
        or tokens["positive"] == tokens["negative"]
    ):
        raise ValueError(
            f"Sparse protocol {path.stem}: answer must be format: token_choice, "
            "score: softmax, with distinct positive and negative tokens."
        )
    aggregation = data["aggregation"]
    if aggregation.get("chunk") != "max" or not isinstance(
        aggregation.get("terminate_on_success"), bool
    ):
        raise ValueError(
            f"Sparse protocol {path.stem}: aggregation needs chunk: max and a "
            "boolean terminate_on_success."
        )
    if data.get("frames") not in FRAMES:
        raise ValueError(
            f"Sparse protocol {path.stem}: frames must be one of {FRAMES}."
        )
    return SparseProtocol(
        name=path.stem,
        path=str(path),
        prompt=prompt,
        images=images,
        positive=tokens["positive"],
        negative=tokens["negative"],
        frames=data["frames"],
        terminate_on_success=aggregation["terminate_on_success"],
    )


class SparseRewardModel(ScoringModel):
    """Frozen sparse success reward model scored by SGLang reward servers.

    Each frame's protocol cameras and the task instruction get one answer; a
    softmax over the next-token log-probabilities of the protocol's negative
    and positive tokens (equal to the softmax over their raw logits: the
    shared normalizer cancels) gives the success probability. The chunk is a
    success when any scored frame reaches ``reward_model.success_threshold``.
    """

    def __init__(self, cfg: Any) -> None:
        self.protocol = load_sparse_protocol(cfg["protocol"])
        self.reward_threshold = float(cfg["success_threshold"])
        self.reward_output_mode = str(cfg["reward"])
        self.views = self.protocol.images.cameras
        super().__init__(
            cfg,
            prompt=self.protocol.prompt,
            images=self.protocol.images,
        )

    def _configure_answers(self) -> None:
        self.positive_token_ids = self.adapter.token_ids(self.protocol.positive)
        self.negative_token_ids = self.adapter.token_ids(self.protocol.negative)
        if len(self.positive_token_ids) != 1 or len(self.negative_token_ids) != 1:
            raise ValueError(
                f"Sparse protocol {self.protocol.name}: each answer token "
                f"({self.protocol.positive!r}, {self.protocol.negative!r}) must "
                "encode to exactly one token of this checkpoint."
            )
        self.yes_token_id = self.positive_token_ids[0]
        self.no_token_id = self.negative_token_ids[0]
        if self.yes_token_id == self.no_token_id:
            raise ValueError(
                "Positive and negative answers must have distinct first token ids."
            )

    def build_prompt_messages(
        self, images: list[Image.Image], task_instruction: str
    ) -> list[dict[str, Any]]:
        """One frame's chat: its prepared images and the instruction."""
        return self.protocol.prompt.messages(
            {"instruction": task_instruction.strip()}, [images]
        )

    def _prepare_image_groups(self, image_groups):
        """RM-only copies of each frame's views, prepared as the protocol says.

        Shared observations stay unchanged; resizing restores the training
        geometry, not lost detail or the real-image distribution.
        """
        return [
            self.adapter.fit_images(self.protocol.images.observation_images(views))
            for views in image_groups
        ]

    def _scored_image_groups(
        self, request: RewardModelRequest
    ) -> list[list[list[Image.Image]]]:
        """Each scored frame's per-branch image groups, in time order."""
        observations = request.next_observations
        if self.protocol.frames == "last":
            observations = observations[-1:]
        groups = []
        for observation in observations:
            views = camera_images(observation, self.views)
            groups.append(
                [
                    [Image.fromarray(view[index].numpy()) for view in views]
                    for index in range(views[0].shape[0])
                ]
            )
        return groups

    @torch.no_grad()
    def score(self, request: RewardModelRequest) -> WorldRewardOutput:
        descriptions = request.task_descriptions
        batch_size, chunk_width = request.actions.shape[:2]
        image_groups_by_frame = self._scored_image_groups(request)
        frame_count = len(image_groups_by_frame)
        image_groups = [
            image_group
            for frame_groups in image_groups_by_frame
            for image_group in frame_groups
        ]
        repeated_descriptions = [
            description for _ in range(frame_count) for description in descriptions
        ]
        micro_batch_size = self.inference_micro_batch_size or len(image_groups)
        scored_batches = []
        for start in range(0, len(image_groups), micro_batch_size):
            images = image_groups[start : start + micro_batch_size]
            instructions = repeated_descriptions[start : start + micro_batch_size]
            scored_batches.append(self._score_image_batch(images, instructions))
        probabilities, yes_logprobs, no_logprobs = (
            torch.cat([batch[index] for batch in scored_batches]) for index in range(3)
        )
        frame_probabilities = (
            probabilities.detach()
            .float()
            .cpu()
            .reshape(frame_count, batch_size)
            .transpose(0, 1)
            .contiguous()
        )
        frame_yes_logprobs = (
            yes_logprobs.detach()
            .float()
            .cpu()
            .reshape(frame_count, batch_size)
            .transpose(0, 1)
            .contiguous()
        )
        frame_no_logprobs = (
            no_logprobs.detach()
            .float()
            .cpu()
            .reshape(frame_count, batch_size)
            .transpose(0, 1)
            .contiguous()
        )
        frame_success_predictions = frame_probabilities >= self.reward_threshold
        chunk_probabilities, best_frame_indices = frame_probabilities.max(dim=1)
        chunk_success_predictions = frame_success_predictions.any(dim=1)
        chunk_yes_logprobs = frame_yes_logprobs.gather(
            1,
            best_frame_indices.unsqueeze(1),
        ).squeeze(1)
        chunk_no_logprobs = frame_no_logprobs.gather(
            1,
            best_frame_indices.unsqueeze(1),
        ).squeeze(1)
        rewards = torch.zeros(batch_size, chunk_width, dtype=torch.float32)
        rewards[:, -1] = (
            chunk_probabilities
            if self.reward_output_mode == "probability"
            else chunk_success_predictions.float()
        )
        terminations = (
            torch.zeros_like(rewards, dtype=torch.bool)
            if self.protocol.terminate_on_success
            else None
        )
        if terminations is not None:
            if self.protocol.frames == "all":
                # The chunk-level contract marks the complete successful
                # chunk terminal; only its final reward slot carries the 0/1.
                terminations[:] = chunk_success_predictions[:, None]
            else:
                terminations[:, -1] = chunk_success_predictions
        return WorldRewardOutput(
            rewards=rewards,
            terminations=terminations,
            metrics={
                "reward_probability": chunk_probabilities.mean(),
                "predicted_positive_rate": chunk_success_predictions.float().mean(),
                "frame_reward_probability": frame_probabilities.mean(),
                "frame_predicted_positive_rate": frame_success_predictions.float().mean(),
                "chunk_success_rate": chunk_success_predictions.float().mean(),
                "scored_frame_count": float(batch_size * frame_count),
            },
            aux={
                "probabilities": chunk_probabilities,
                "yes_probabilities": chunk_probabilities,
                "no_probabilities": 1.0 - chunk_probabilities,
                "yes_logprobs": chunk_yes_logprobs,
                "no_logprobs": chunk_no_logprobs,
                "yes_token_id": self.yes_token_id,
                "no_token_id": self.no_token_id,
                "success_predictions": chunk_success_predictions,
                "frame_probabilities": frame_probabilities,
                "frame_yes_probabilities": frame_probabilities,
                "frame_no_probabilities": 1.0 - frame_probabilities,
                "frame_yes_logprobs": frame_yes_logprobs,
                "frame_no_logprobs": frame_no_logprobs,
                "frame_success_predictions": frame_success_predictions,
                "best_frame_indices": best_frame_indices,
                "scored_frame_count": frame_count,
            },
        )

    def _score_image_batch(self, images, instructions):
        prepared = self._prepare_image_groups(images)
        messages = [
            self.build_prompt_messages(group, instruction)
            for group, instruction in zip(prepared, instructions)
        ]
        logprobs = self.executor.next_token_logprobs(
            messages, [self.no_token_id, self.yes_token_id]
        )
        return logprobs.softmax(-1)[:, 1], logprobs[:, 1], logprobs[:, 0]


SPARSE_REWARDS = ("binary", "probability")


class SparseBackend:
    """One next-token success score per selected frame."""

    def normalize(self, cfg: Any) -> None:
        from rehearsal.embodiments import embodiment_for_cfg

        normalize_srt_cfg(cfg, keys={"protocol", "success_threshold", "reward"})
        reward = cfg.reward_model
        # A bundled protocol name or a protocol file; stored as the resolved file.
        reward.protocol = str(resolve_protocol_path(reward.protocol))
        protocol = load_sparse_protocol(reward.protocol)
        if reward.max_length < 2:
            raise ValueError("reward_model.max_length must be an integer >= 2.")
        threshold = reward.success_threshold
        if (
            type(threshold) not in (int, float)
            or not math.isfinite(threshold)
            or not 0.0 <= threshold <= 1.0
        ):
            raise ValueError("reward_model.success_threshold must be in [0, 1].")
        reward.success_threshold = float(threshold)
        if reward.reward not in SPARSE_REWARDS:
            raise ValueError(f"reward_model.reward must be one of {SPARSE_REWARDS}.")
        env_type = cfg.env.train.env_type
        cameras = embodiment_for_cfg(cfg).cameras
        unknown = sorted(set(protocol.images.cameras) - set(cameras))
        if unknown:
            raise ValueError(
                f"Sparse protocol {protocol.name} uses cameras {unknown}; "
                f"{env_type} has {list(cameras)}."
            )

    def spec(self, cfg: Any) -> RewardSpec:
        images = load_sparse_protocol(cfg.reward_model.protocol).images
        # A bf16 output head quantizes the binary token probability near the
        # success threshold. Score from fp32 logits even when weights are bf16.
        return RewardSpec(
            cameras=images.cameras,
            srt=SRTSpec(
                images.images_per_observation,
                images.engine_processor_kwargs,
                fp32_lm_head=True,
            ),
        )

    def build(self, cfg: Any, *, urls: tuple[str, ...]) -> SparseRewardModel:
        return SparseRewardModel(with_server_urls(cfg, urls))
