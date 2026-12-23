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
#
# This file includes third-party code used under OpenMDW-1.1
# (licenses/LICENSE-OpenMDW-1.1.txt, see THIRD_PARTY_NOTICES.md).
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Portions derived from NVIDIA cosmos-framework,
# source: cosmos_framework/data/generator/augmentors/idle_frames_text_info.py
# This file has been modified from its original version by Cirquar Technologies.

"""Append idle-frame count metadata to the inference caption.

The label is a Pi0.7-style episode-metadata field encoded as plain text. It
records how many frames of the action chunk were "idle" out of the total action
frames (i.e. the relative-pose delta is close to identity and the gripper
command does not change). The upstream dataset is responsible for populating
``data_dict[idle_frames_key]`` via
:func:`rehearsal.world_models.cosmos.conditioning.pose_utils.compute_idle_frames`.

Inference preserves the idle-frame count whenever it is available.
"""

from __future__ import annotations

import logging

import torch

DEFAULT_TEMPLATE = "IdleFrames: {n} out of {m}."
FALLBACK_TEMPLATE = "IdleFrames: {n}."


class IdleFramesTextInfo:
    """Augmentor that appends ``IdleFrames: N out of M.`` to the caption.

    Reads ``data_dict[idle_frames_key]`` (set by the dataset layer) and appends
    a textual marker to the caption, modeled after
    :class:`ResolutionTextInfo` and :class:`DurationFPSTextTimeStamps`.

    Example:
        Original caption: "pick up the cup"
        Augmented:        "pick up the cup. IdleFrames: 0 out of 16."

    Args:
        input_keys (list): Input keys (not used, kept for API compatibility).
        output_keys (list): Output keys (not used, kept for API compatibility).
        args (dict): Configuration arguments:
            - caption_key (str): Key for caption in data_dict. Default ``"ai_caption"``.
            - idle_frames_key (str): Key for the idle-frame integer in data_dict.
              Default ``"idle_frames"``.
            - total_frames_key (str): Optional key for the total frame integer
              in data_dict. Default ``"idle_frames_total"``.
            - action_key (str): Key for the action tensor used to infer total
              frames when ``total_frames_key`` is missing. Default ``"action"``.
            - template (str): Format string for the appended segment.
              Default ``"IdleFrames: {n} out of {m}."``.
            - separator (str): Separator inserted between the original caption
              and the new segment. Default ``". "``.
            - enabled (bool): Whether the augmentor is active. Default True.
    """

    def __init__(
        self,
        input_keys: list | None = None,
        output_keys: list | None = None,
        args: dict | None = None,
    ) -> None:

        args = args or {}
        self.caption_key: str = args.get("caption_key", "ai_caption")
        self.idle_frames_key: str = args.get("idle_frames_key", "idle_frames")
        self.total_frames_key: str = args.get("total_frames_key", "idle_frames_total")
        self.action_key: str = args.get("action_key", "action")
        self.template: str = args.get("template", DEFAULT_TEMPLATE)
        self.default_separator: str = args.get("separator", ". ")
        self.enabled: bool = bool(args.get("enabled", True))

    def _get_scalar_int(self, value: object, key: str) -> int | None:
        """Parse an optional scalar integer metadata value."""

        if value is None:
            return None

        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                logging.getLogger(__name__).warning(
                    f"IdleFramesTextInfo: expected scalar tensor at '{key}', got shape {tuple(value.shape)}. Skipping.",
                )
                return None
            return int(value.item())

        try:
            return int(value)
        except (TypeError, ValueError):
            logging.getLogger(__name__).warning(
                f"IdleFramesTextInfo: expected integer-compatible value at "
                f"'{key}', got {type(value).__name__}. Skipping.",
            )
            return None

    def _get_total_frames(self, data_dict: dict) -> int | None:
        """Resolve the total action-frame count for the idle-frame text."""

        total_frames = self._get_scalar_int(
            data_dict.get(self.total_frames_key), self.total_frames_key
        )
        if total_frames is not None:
            return total_frames

        action = data_dict.get(self.action_key)
        if isinstance(action, torch.Tensor):
            if action.ndim == 0:
                logging.getLogger(__name__).warning(
                    f"IdleFramesTextInfo: expected action tensor at "
                    f"'{self.action_key}' to have a frame dimension. Skipping total frames.",
                )
                return None
            return int(action.shape[0])

        try:
            return len(action) if action is not None else None
        except TypeError:
            return None

    def __call__(self, data_dict: dict) -> dict | None:
        """Append ``IdleFrames: N out of M.`` to ``data_dict[caption_key]`` in place.

        Returns the input dict unchanged when:

        - the augmentor is disabled,
        - ``idle_frames_key`` is missing or ``None`` (e.g. non-action sample),
        - the caption is missing, empty, or not a string/dict (unconditional case).

        For dict-typed captions (the JSON-caption code path), the idle-frame
        integer is added under ``"idle_frames"`` and the total count, when
        available, is added under ``"idle_frames_total"``.
        """
        if not self.enabled:
            return data_dict

        n = self._get_scalar_int(
            data_dict.get(self.idle_frames_key), self.idle_frames_key
        )
        if n is None:
            return data_dict

        m = self._get_total_frames(data_dict)

        if self.caption_key not in data_dict:
            return data_dict
        caption = data_dict[self.caption_key]

        if isinstance(caption, str):
            if caption == "":
                return data_dict
            metadata_text = (
                self.template.format(n=n, m=m)
                if m is not None
                else FALLBACK_TEMPLATE.format(n=n)
            )
            separator = (
                " " if caption.rstrip().endswith(".") else self.default_separator
            )
            data_dict[self.caption_key] = caption + separator + metadata_text
        elif isinstance(caption, dict):
            data_dict[self.caption_key]["idle_frames"] = n
            if m is not None:
                data_dict[self.caption_key]["idle_frames_total"] = m
        else:
            return data_dict

        return data_dict
