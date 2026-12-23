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

"""Reward protocol files: how one trained reward model is prompted and read.

A reward model is trained on one prompt, one way of preparing images and one
answer format. Its protocol file (``reward_model.protocol``: a bundled name
from ``configs/reward_model/protocols/``, or a path, for example a file
shipped next to the checkpoint) states them, so another reward model needs
another file, not new code. ``type`` selects the scoring flow:

- ``sparse``: one success probability per imagined frame, read from the
  logits of two answer tokens (:mod:`rehearsal.rewards.sparse`).
- ``rubric``: generated criterion labels for a window of observations
  (:mod:`rehearsal.rewards.rubric_spec`).

Both share the ``prompt`` and ``images`` sections parsed here. Choices that
belong to an experiment rather than to the trained model (the success
threshold, binary or probability rewards, the rubric soft weight) stay in the
recipe's ``reward_model`` section.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image

#: The example protocol can be selected by name. Supply other protocols by path.
BUNDLED = Path(__file__).resolve().parents[2] / "configs/reward_model/protocols"
#: ``images.layout``: the views of one observation side by side in one image,
#: or one image per view.
LAYOUTS = ("side_by_side", "separate")
#: ``prompt.images``: where the observations' images sit in the user turn.
IMAGE_POSITIONS = ("after_text", "before_text")
#: ``images.fit``: who fits images to the model's patch grid. ``processor``
#: leaves it to the server's processor; ``qwen_vl_utils`` prefits them as the
#: Qwen-VL SFT data loader did, and the server does not resize again.
FITS = ("processor", "qwen_vl_utils")
RESIZES = {"bilinear": Image.Resampling.BILINEAR, "bicubic": Image.Resampling.BICUBIC}


def resolve_protocol_path(value: Any) -> Path:
    """A bundled protocol name, or the path of a protocol file."""
    value = str(value)
    if "/" not in value and not value.endswith((".yaml", ".yml")):
        path = BUNDLED / f"{value}.yaml"
    else:
        path = Path(value).expanduser()
    if not path.is_file():
        bundled = sorted(p.stem for p in BUNDLED.glob("*.yaml"))
        raise ValueError(
            f"reward_model.protocol {value!r} is no protocol file ({path}); "
            f"bundled: {bundled}."
        )
    return path.resolve()


def read_protocol(value: Any, expected: str) -> tuple[Path, dict]:
    """The resolved path and contents of a protocol file of type ``expected``."""
    path = resolve_protocol_path(value)
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict) or not isinstance(data.get("type"), str):
        raise ValueError(f"Reward protocol {path} must declare type: {expected}.")
    if data["type"] != expected:
        raise ValueError(
            f"Reward protocol {path.stem} is a {data['type']} protocol; "
            f"reward_model.type={expected} needs a {expected} one."
        )
    return path, data


def _choice(value: Any, choices: tuple[str, ...] | dict, key: str) -> Any:
    if value not in choices:
        raise ValueError(f"Reward protocol {key} must be one of {tuple(choices)}.")
    return value


@dataclass(frozen=True)
class PromptSpec:
    """The ``prompt`` section: chat turns, image placement and template arguments."""

    user: str
    system: str | None = None
    images: str = "after_text"
    observation_prefix: str = ""
    observation_suffix: str = ""
    chat_template_kwargs: dict = field(default_factory=dict)
    #: When set, the rendered chat must end with it: the model answers after it.
    generation_prompt: str | None = None

    @classmethod
    def parse(cls, data: dict) -> PromptSpec:
        return cls(
            user=data["user"],
            system=data.get("system"),
            images=_choice(
                data.get("images", "after_text"), IMAGE_POSITIONS, "prompt.images"
            ),
            observation_prefix=data.get("observation_prefix", ""),
            observation_suffix=data.get("observation_suffix", ""),
            chat_template_kwargs=dict(data.get("chat_template_kwargs") or {}),
            generation_prompt=data.get("generation_prompt"),
        )

    def messages(
        self, fields: dict[str, Any], observations: list[list[Any]]
    ) -> list[dict]:
        """The chat messages: ``observations`` holds each observation's images."""
        content = []
        for index, images in enumerate(observations):
            content.append(
                {"type": "text", "text": self.observation_prefix.format(index=index)}
            )
            content.extend({"type": "image", "image": image} for image in images)
            content.append(
                {"type": "text", "text": self.observation_suffix.format(index=index)}
            )
        text = {"type": "text", "text": self.user.format(**fields)}
        content = [text, *content] if self.images == "after_text" else [*content, text]
        # Empty text parts would change the chat template's output.
        content = [part for part in content if part["type"] != "text" or part["text"]]
        messages = [{"role": "user", "content": content}]
        if self.system is not None:
            messages.insert(
                0, {"role": "system", "content": self.system.format(**fields)}
            )
        return messages

    def render(self, processor: Any, messages: list[dict]) -> str:
        """Apply the checkpoint's own chat template."""
        text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            **self.chat_template_kwargs,
        )
        if self.generation_prompt is not None and not text.endswith(
            self.generation_prompt
        ):
            raise ValueError(
                "The processor's chat template must end with the protocol's "
                f"generation_prompt {self.generation_prompt!r}."
            )
        return text


def message_images(messages: list[dict]) -> list[Any]:
    """The images of chat messages, in prompt order."""
    return [
        part["image"]
        for message in messages
        if not isinstance(message["content"], str)
        for part in message["content"]
        if part["type"] == "image"
    ]


@dataclass(frozen=True)
class ImageSpec:
    """The ``images`` section: which views, and how the model saw them in training."""

    cameras: tuple[str, ...]
    layout: str = "side_by_side"
    #: [height, width] every view is resized to first; None keeps it.
    size: tuple[int, int] | None = None
    resize: str = "bilinear"
    #: [height, width] of a black cell each (resized) view is centred in, as
    #: the reward model's pictures were composed; None: no cell.
    cell: tuple[int, int] | None = None
    swap_red_blue: bool = False
    #: Arguments of the checkpoint's processor (for example pixel bounds).
    processor_kwargs: dict = field(default_factory=dict)
    fit: str = "processor"

    @classmethod
    def parse(cls, data: dict) -> ImageSpec:
        cameras = data.get("cameras")
        if (
            not isinstance(cameras, list)
            or not cameras
            or not all(isinstance(name, str) and name.strip() for name in cameras)
            or len(set(cameras)) != len(cameras)
        ):
            raise ValueError("Reward protocol images.cameras must name distinct views.")
        size, cell = data.get("size"), data.get("cell")
        for name, value in (("size", size), ("cell", cell)):
            if value is not None and not (
                isinstance(value, list)
                and len(value) == 2
                and all(type(side) is int and side > 0 for side in value)
            ):
                raise ValueError(
                    f"Reward protocol images.{name} must be [height, width]."
                )
        if cell is not None and (
            size is None or any(inner > outer for inner, outer in zip(size, cell))
        ):
            raise ValueError("Reward protocol images.cell must hold images.size.")
        if not isinstance(data.get("swap_red_blue", False), bool):
            raise ValueError("Reward protocol images.swap_red_blue must be a boolean.")
        processor_kwargs = dict(data.get("processor_kwargs") or {})
        if ("min_pixels" in processor_kwargs) != ("max_pixels" in processor_kwargs):
            raise ValueError(
                "Reward protocol images.processor_kwargs must set min_pixels and "
                "max_pixels together."
            )
        return cls(
            cameras=tuple(cameras),
            layout=_choice(
                data.get("layout", "side_by_side"), LAYOUTS, "images.layout"
            ),
            size=None if size is None else (size[0], size[1]),
            resize=_choice(data.get("resize", "bilinear"), RESIZES, "images.resize"),
            cell=None if cell is None else (cell[0], cell[1]),
            swap_red_blue=data.get("swap_red_blue", False),
            processor_kwargs=processor_kwargs,
            fit=_choice(data.get("fit", "processor"), FITS, "images.fit"),
        )

    @property
    def images_per_observation(self) -> int:
        return 1 if self.layout == "side_by_side" else len(self.cameras)

    @property
    def load_kwargs(self) -> dict:
        """``processor_kwargs`` as the checkpoint's processor is loaded with
        them: the pixel bounds as the ``size`` the image processor makes of
        them (``shortest_edge`` / ``longest_edge``). Loaded as ``min_pixels``
        / ``max_pixels``, Transformers 5.19 also passes them to every call of
        the processor, which 5.23 stops accepting."""
        kwargs = dict(self.processor_kwargs)
        if "min_pixels" in kwargs:
            kwargs["size"] = {
                "shortest_edge": kwargs.pop("min_pixels"),
                "longest_edge": kwargs.pop("max_pixels"),
            }
        return kwargs

    @property
    def engine_processor_kwargs(self) -> dict:
        """What the server's multimodal processor is told."""
        return (
            {"do_resize": False}
            if self.fit == "qwen_vl_utils"
            else dict(self.processor_kwargs)
        )

    def observation_images(self, views: list[Any]) -> list[Image.Image]:
        """One observation's images from its views (HxWx3 uint8, in camera order)."""
        images = []
        for view in views:
            array = np.asarray(view)
            if self.swap_red_blue:
                # For a reward model trained on BGR-ordered images.
                array = np.ascontiguousarray(array[..., ::-1])
            image = Image.fromarray(array)
            if self.size is not None and image.size != self.size[::-1]:
                image = image.resize(self.size[::-1], RESIZES[self.resize])
            if self.cell is not None:
                height, width = self.cell
                framed = Image.new("RGB", (width, height))
                framed.paste(
                    image, ((width - image.width) // 2, (height - image.height) // 2)
                )
                image = framed
            images.append(image)
        if self.layout == "separate":
            return images
        output = Image.new(
            "RGB", (sum(image.width for image in images), images[0].height)
        )
        left = 0
        for image in images:
            output.paste(image, (left, 0))
            left += image.width
        return [output]

    def fit_images(
        self, processor: Any, images: list[Image.Image]
    ) -> list[Image.Image]:
        """Prefit images as training did, so the server sees the same pixels."""
        if self.fit == "processor":
            return images
        from qwen_vl_utils import fetch_image

        vision = processor.image_processor
        pixels = {
            "min_pixels": vision.size.shortest_edge,
            "max_pixels": vision.size.longest_edge,
        }
        return [
            fetch_image({"image": image, **pixels}, image_patch_size=vision.patch_size)
            for image in images
        ]
