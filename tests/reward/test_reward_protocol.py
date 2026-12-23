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

"""The shared protocol sections and the sparse protocol file, without models."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import yaml
from _fakes.reward_protocols import protocol_path, sparse_protocol
from PIL import Image

from rehearsal.rewards.protocol import BUNDLED, ImageSpec, PromptSpec, read_protocol
from rehearsal.rewards.rubric_spec import load_protocol
from rehearsal.rewards.sparse import load_sparse_protocol

SPARSE = sparse_protocol("realworld")


def write(tmp_path, data, name="protocol.yaml"):
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data))
    return str(path)


def changed(**sections):
    data = copy.deepcopy(SPARSE)
    for key, value in sections.items():
        if isinstance(value, dict) and isinstance(data.get(key), dict):
            data[key].update(value)
        else:
            data[key] = value
    return data


def test_only_the_toy_protocol_is_bundled():
    assert set(BUNDLED.iterdir()) == {BUNDLED / "robodojo_toy.yaml"}
    assert load_protocol("robodojo_toy").format == "rating"


def test_external_protocols_declare_their_type():
    sparse = load_sparse_protocol(protocol_path("realworld", "sparse"))
    assert sparse.images.cameras == ("head", "left_wrist", "right_wrist")
    assert (sparse.positive, sparse.negative, sparse.frames) == ("1", "0", "all")
    assert sparse.images.engine_processor_kwargs == {}
    rubric = load_protocol(protocol_path("robocasa", "rubric"))
    assert rubric.images.fit == "qwen_vl_utils"
    assert rubric.images.engine_processor_kwargs == {"do_resize": False}
    assert rubric.images.processor_kwargs == {"min_pixels": 4096, "max_pixels": 524288}
    # The processor loads the pixel bounds as its size.
    assert rubric.images.load_kwargs == {
        "size": {"shortest_edge": 4096, "longest_edge": 524288}
    }
    with pytest.raises(ValueError, match="sparse protocol"):
        load_protocol(protocol_path("realworld", "sparse"))
    with pytest.raises(ValueError, match="rubric protocol"):
        load_sparse_protocol(protocol_path("robocasa", "rubric"))


def test_a_protocol_file_may_live_next_to_its_checkpoint(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    path = write(checkpoint, SPARSE, "reward_protocol.yaml")
    assert load_sparse_protocol(path).name == "reward_protocol"


def test_a_protocol_without_a_type_is_rejected(tmp_path):
    data = changed()
    del data["type"]
    with pytest.raises(ValueError, match="must declare type"):
        read_protocol(write(tmp_path, data), "sparse")


@pytest.mark.parametrize(
    ("sections", "match"),
    [
        ({"images": {"cameras": []}}, "cameras"),
        ({"images": {"cameras": ["head", "head"]}}, "cameras"),
        ({"images": {"size": [240]}}, "size"),
        ({"images": {"layout": "grid"}}, "layout"),
        ({"images": {"resize": "nearest"}}, "resize"),
        ({"images": {"fit": "smart"}}, "fit"),
        ({"images": {"swap_red_blue": "false"}}, "swap_red_blue"),
        ({"images": {"processor_kwargs": {"max_pixels": 1024}}}, "together"),
        ({"prompt": {"images": "between"}}, "prompt.images"),
        ({"prompt": {"user": "Done? {task_instruction}"}}, "exactly"),
        ({"prompt": {"system": "Judge."}}, "no system"),
        ({"answer": {"format": "generate"}}, "token_choice"),
        ({"answer": {"tokens": {"positive": "1", "negative": "1"}}}, "distinct"),
        ({"answer": {"score": "sigmoid"}}, "softmax"),
        ({"aggregation": {"chunk": "mean"}}, "chunk: max"),
        ({"aggregation": {"terminate_on_success": "yes"}}, "terminate_on_success"),
        ({"frames": "first"}, "frames"),
    ],
)
def test_sparse_protocol_rejects_what_it_cannot_serve(tmp_path, sections, match):
    with pytest.raises(ValueError, match=match):
        load_sparse_protocol(write(tmp_path, changed(**sections)))


def test_images_are_swapped_resized_then_laid_out():
    views = [np.zeros((4, 6, 3), np.uint8) for _ in range(2)]
    views[0][..., 0] = 200
    views[1][..., 2] = 50
    spec = ImageSpec(cameras=("a", "b"), size=(2, 3), swap_red_blue=True)
    (image,) = spec.observation_images(views)
    assert image.size == (6, 2)
    pixels = np.asarray(image)
    assert pixels[0, 0].tolist() == [0, 0, 200]
    assert pixels[0, 3].tolist() == [50, 0, 0]
    separate = ImageSpec(cameras=("a", "b"), layout="separate")
    assert [im.size for im in separate.observation_images(views)] == [(6, 4)] * 2
    assert separate.images_per_observation == 2
    # The source views are never changed.
    assert views[0][0, 0].tolist() == [200, 0, 0]


def test_processor_fit_passes_images_and_processor_arguments_through():
    spec = ImageSpec(cameras=("a",), processor_kwargs={"max_pixels": 1024})
    images = [Image.new("RGB", (8, 8))]
    assert spec.fit_images(processor=None, images=images) is images
    assert spec.engine_processor_kwargs == {"max_pixels": 1024}


def test_prompt_places_images_before_or_after_the_text():
    images = [["i0a", "i0b"], ["i1a"]]
    after = PromptSpec(
        user="Task: {instruction}",
        system="Judge {instruction}.",
        observation_prefix="O{index}: ",
    )
    messages = after.messages({"instruction": "x"}, images)
    assert messages[0] == {"role": "system", "content": "Judge x."}
    assert [part.get("text", part.get("image")) for part in messages[1]["content"]] == [
        "Task: x",
        "O0: ",
        "i0a",
        "i0b",
        "O1: ",
        "i1a",
    ]
    before = PromptSpec(user="Task: {instruction}", images="before_text")
    (message,) = before.messages({"instruction": "x"}, [["only"]])
    assert [part["type"] for part in message["content"]] == ["image", "text"]


def test_render_requires_the_protocol_generation_prompt():
    class Processor:
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs == {
                "tokenize": False,
                "add_generation_prompt": True,
                "enable_thinking": False,
            }
            return "chat<|assistant|>"

    prompt = PromptSpec(user="u", chat_template_kwargs={"enable_thinking": False})
    assert prompt.render(Processor(), []) == "chat<|assistant|>"
    strict = PromptSpec(
        user="u",
        chat_template_kwargs={"enable_thinking": False},
        generation_prompt="<think>\n",
    )
    with pytest.raises(ValueError, match="generation_prompt"):
        strict.render(Processor(), [])
