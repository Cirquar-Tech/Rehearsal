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

"""Build Cosmos inputs from the conditioning schema in the serving contract.

Registry checkpoints specify the camera ordering, prompt, action channels and
native state normalization. RoboCasa checkpoints use the OSC12 mapping. The
latter is also used for checkpoints predating the conditioning field.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, NamedTuple, Union

import numpy as np
import torch

from . import conditioning as cond
from . import layout as lay


def caption_text(data: Mapping[str, Any]) -> str:
    """The transformed sample's caption as the text tokenizer receives it."""
    caption = data["ai_caption"]
    return caption if isinstance(caption, str) else json.dumps(caption)


def first_frames(data: Mapping[str, Any], views: int) -> np.ndarray:
    """Frame 0 of every view of a transformed sample: uint8 ``[V, H, W, 3]`` on its canvas."""
    video = data["video"]  # [3, V*F, H, W], camera-major
    first = video.reshape(3, views, -1, *video.shape[-2:])[:, :, 0]
    return first.permute(1, 2, 3, 0).contiguous().numpy()


class BranchInputs(NamedTuple):
    """One branch's model inputs.

    Attributes:
        token_ids: Chat-templated caption tokens, EOS and ``<|vision_start|>``.
        payload: Clean payload ``[2N+1, max_action_dim]`` (actions, then states;
            rows ``s_1..s_N`` are replaced by noise).
        frames: uint8 ``[V, H, W, 3]`` current frames on the model's canvas.
    """

    token_ids: list[int]
    payload: torch.Tensor
    frames: np.ndarray


class RoboCasaConditioner:
    """The RoboCasa package's hand-built conditioning (:mod:`.conditioning`).

    Args:
        contract: The checkpoint's serving contract.
        tokenizer: The checkpoint's text tokenizer.
    """

    def __init__(self, contract: Mapping[str, Any], tokenizer: Any) -> None:
        self.contract = contract
        self.tokenizer = tokenizer
        #: Latent rows and columns per view frame (the checkpoint's own size).
        self.latent_size = (
            int(contract["height"]) // lay.VAE_STRIDE,
            int(contract["width"]) // lay.VAE_STRIDE,
        )

    def inputs(self, prompt: str, wire: Mapping[str, Any]) -> BranchInputs:
        """Build a branch's model inputs from its task text and wire arrays."""
        stream = cond.action_stream(wire["actions"])
        text = cond.caption(prompt, stream, self.contract)
        state = cond.encode_state(wire["state"], self.contract)
        return BranchInputs(
            cond.text_token_ids(text, self.tokenizer),
            cond.payload(stream, state, self.contract),
            wire["frames"],
        )

    def outputs(
        self, video: torch.Tensor, rows: torch.Tensor
    ) -> tuple[np.ndarray, np.ndarray]:
        """Decoded uint8 video ``[V,T+1,H,W,3]`` and native16 states ``[T+1,16]``."""
        return video.cpu().numpy(), cond.decode_states(rows, self.contract).numpy()

    def warmup_state(self) -> np.ndarray:
        """A valid native16 state (identity xyzw quaternions)."""
        state = np.zeros(int(self.contract["state_dim"]), dtype=np.float64)
        state[6] = state[13] = 1.0
        return state


class RegistryConditioner:
    """Conditioning of a registry checkpoint using its prompt and action schema.

    Args:
        contract: The checkpoint's serving contract.
        config: The package's :class:`~rehearsal.world_models.cosmos.config.CosmosConfig`.
        tokenizer: The checkpoint's text tokenizer.
    """

    def __init__(
        self, contract: Mapping[str, Any], config: Any, tokenizer: Any
    ) -> None:
        from rehearsal.world_models.cosmos.conditioning.transforms import (
            ActionTransformPipeline,
        )

        self.contract = contract
        self.config = config
        self.tokenizer = tokenizer
        self.embodiment_id = int(contract["embodiment_id"])
        self.embodiment = config.embodiment(self.embodiment_id)
        self.cameras = config.cosmos_embodiment(self.embodiment_id).cameras
        self.size = (int(contract["height"]), int(contract["width"]))
        #: Latent rows and columns of the views' content (the padded canvas is
        #: cropped after encoding, as cosmos_framework's _remove_padding_from_latent).
        self.latent_size = (
            self.size[0] // lay.VAE_STRIDE,
            self.size[1] // lay.VAE_STRIDE,
        )
        # Training's transform, without tokenization (the caption is tokenized
        # with the checkpoint's tokenizer) or caption dropout.
        self.transform = ActionTransformPipeline(config)

    def native_sample(self, prompt: str, wire: Mapping[str, Any]) -> dict[str, Any]:
        """The native sample of a branch: its current frame and state over the whole window.

        Only frame 0, ``s_0`` and the actions are model inputs; the copies fill
        the window's shape and become noise slots.
        """
        frames = torch.from_numpy(np.ascontiguousarray(wire["frames"]))
        views, height, width, _ = frames.shape
        count = self.config.temporal.num_frames
        states = np.repeat(
            np.asarray(wire["state"], dtype=np.float64)[None], count, axis=0
        )
        return {
            "embodiment_id": self.embodiment_id,
            "video": frames[:, None].expand(views, count, height, width, 3),
            "views": [{"camera_key": camera} for camera in self.cameras],
            "action_valid_mask": torch.ones(count - 1, dtype=torch.bool),
            "actions": torch.as_tensor(
                np.asarray(wire["actions"]), dtype=torch.float32
            ),
            "state_valid_mask": torch.ones(count, dtype=torch.bool),
            "states": torch.from_numpy(states),
            "task_text": prompt,
            "condition_frame_length": self.config.temporal.condition_frames,
        }

    def transformed(self, prompt: str, wire: Mapping[str, Any]) -> dict[str, Any]:
        """The encoded branch (caption, padded video, payload)."""
        from rehearsal.world_models.cosmos.conditioning.encoding import build_raw_sample

        raw = build_raw_sample(self.native_sample(prompt, wire), self.config)
        return self.transform(raw)

    def inputs(self, prompt: str, wire: Mapping[str, Any]) -> BranchInputs:
        """Build a branch's model inputs from its task text and wire arrays."""
        data = self.transformed(prompt, wire)
        return BranchInputs(
            cond.text_token_ids(caption_text(data), self.tokenizer),
            data["action"].float(),
            first_frames(data, len(self.cameras)),
        )

    def outputs(
        self, video: torch.Tensor, rows: torch.Tensor
    ) -> tuple[np.ndarray, np.ndarray]:
        """Frames at the views' size ``[V,T+1,H,W,3]`` and native states ``[T+1,S]``.

        The latents hold the views' content only, so the decoded frames are
        the views' size already; the crop keeps exactly ``H x W``.
        """
        height, width = self.size
        states = self.embodiment.state.decode_tensor(rows.double().cpu())
        return video[:, :, :height, :width].cpu().numpy(), states.numpy()

    def warmup_state(self) -> np.ndarray:
        """The native state at the normalization mean (valid rotations)."""
        encoded = torch.zeros(1, self.embodiment.state.encoded_dim, dtype=torch.float64)
        return self.embodiment.state.decode_tensor(encoded)[0].numpy()


def make_conditioner(
    contract: Mapping[str, Any], model_path: Union[str, Path], tokenizer: Any
) -> Union[RoboCasaConditioner, RegistryConditioner]:
    """The conditioner the contract names (``robocasa`` when it names none)."""
    kind = contract.get("conditioning", "robocasa")
    if kind == "robocasa":
        return RoboCasaConditioner(contract, tokenizer)
    if kind == "registry":
        from rehearsal.world_models.cosmos.config import CosmosConfig

        return RegistryConditioner(
            contract, CosmosConfig.load(Path(model_path)), tokenizer
        )
    raise ValueError(f"unknown Cosmos conditioning {kind!r}")
