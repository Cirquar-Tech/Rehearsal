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

"""Contract tests for the protocol-agnostic rubric reward model base class."""

import json
from typing import ClassVar

import pytest
import torch
from _fakes.recipe import server_options
from PIL import Image

from rehearsal.rewards import common as common_module
from rehearsal.rewards import scoring as scoring_module
from rehearsal.rewards.protocol import ImageSpec, PromptSpec, message_images
from rehearsal.rewards.rubric import RubricRewardModel


class FakeTokenizer:
    padding_side = "right"
    eos_token_id = 99

    def decode(self, token_ids, **kwargs):
        assert kwargs == {
            "skip_special_tokens": True,
            "clean_up_tokenization_spaces": False,
        }
        return "".join(chr(token - 1000) for token in token_ids)


class FakeProcessor:
    def __init__(self):
        self.tokenizer = FakeTokenizer()

    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"][0]["text"]

    def __call__(self, **kwargs):
        return {"input_ids": torch.tensor([[1]])}

    loads: ClassVar[list] = []

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        assert kwargs["local_files_only"] and not kwargs["trust_remote_code"]
        cls.loads.append(kwargs)
        return cls()


class FakeExecutor:
    """A reward server client returning each response's characters as tokens."""

    def __init__(self, cfg, *, prompt, adapter):
        self.config = {
            "batch_size": cfg["inference_micro_batch_size"],
            "mm_processor_kwargs": adapter.engine_processor_kwargs,
        }
        self.calls = []
        self.responses = []
        self.reason = "stop"
        self.failure = None
        self.lifecycle = []

    def generate(self, messages, eos_token_ids, max_new_tokens):
        self.calls.append(
            {
                "messages": messages,
                "eos_token_ids": eos_token_ids,
                "max_new_tokens": max_new_tokens,
            }
        )
        if self.failure:
            raise RuntimeError(self.failure)
        return [
            {
                "token_ids": [
                    ord(char) + 1000
                    for char in (self.responses.pop(0) if self.responses else "ok")
                ],
                "finish_reason": self.reason,
            }
            for _ in messages
        ]

    def close(self):
        self.lifecycle.append("close")


class TwoImageJudge(RubricRewardModel):
    """A minimal protocol: two images per prompt, generations returned as-is."""

    images_per_prompt = 2
    image_spec = ImageSpec(
        cameras=("head",),
        processor_kwargs={"min_pixels": 64, "max_pixels": 4096},
        fit="qwen_vl_utils",
    )

    def _load_rubrics(self, path):
        return json.loads(open(path).read())

    prompt_spec = PromptSpec(user="{index}")

    def score(self, request):
        image = Image.new("RGB", (16, 8))
        return self._generate_batch(
            [
                self.prompt_spec.messages({"index": f"prompt {i}"}, [[image, image]])
                for i in range(len(request))
            ]
        )


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setattr(scoring_module, "SglangRewardExecutor", FakeExecutor)
    monkeypatch.setattr(common_module, "processor_class", lambda: FakeProcessor)
    rubrics = tmp_path / "rubrics.json"
    rubrics.write_text(json.dumps({"task": {}}))
    (tmp_path / "generation_config.json").write_text(
        json.dumps({"eos_token_id": [77, 88]})
    )
    return {
        "type": "rubric",
        "model": {"path": str(tmp_path)},
        "server": {
            "urls": ["http://reward:8000"],
            "options": server_options("rubric"),
        },
        "rubrics_path": str(rubrics),
        "soft_weight": 0.5,
        "inference_micro_batch_size": 4,
        "max_new_tokens": 256,
        "max_length": 1024,
    }


def test_base_class_requires_a_protocol(cfg):
    with pytest.raises(TypeError, match="abstract"):
        RubricRewardModel(cfg)


def test_generation_uses_checkpoint_eos_and_lifecycle(cfg):
    model = TwoImageJudge(cfg)
    assert model.executor.config["batch_size"] == 4
    assert not list(model.parameters()) and not model.train().training
    assert model.executor.lifecycle == [], "A judge must not wake its servers."
    model.executor.responses = ["first", "second"]
    generations = model.score([0, 1])
    assert [g.response for g in generations] == ["first", "second"]
    assert [g.token_count for g in generations] == [5, 6]
    assert not any(g.reached_token_limit for g in generations)
    (call,) = model.executor.calls
    assert call["eos_token_ids"] == [77, 88], "Use the checkpoint EOS list."
    assert call["max_new_tokens"] == 256
    assert [len(message_images(chat)) for chat in call["messages"]] == [2, 2]
    assert model.reload() == {}
    assert model.offload() == {}
    model.close()
    assert model.executor.lifecycle == ["close"]


@pytest.mark.parametrize(
    "failure", ["CUDA out of memory", "SGLang process exited", "timeout"]
)
def test_runtime_failure_is_raised(cfg, failure):
    model = TwoImageJudge(cfg)
    model.executor.failure = failure
    with pytest.raises(RuntimeError, match=failure):
        model.score([0])


def test_truncated_generation_is_flagged(cfg):
    model = TwoImageJudge(cfg)
    model.executor.reason = "length"
    (generation,) = model.score([0])
    assert generation.reached_token_limit


def test_servers_take_prefitted_images(cfg):
    model = TwoImageJudge(cfg)
    assert model.executor.config["mm_processor_kwargs"] == {"do_resize": False}
    # The protocol's pixel bounds reach the host processor as its size.
    assert FakeProcessor.loads[-1]["size"] == {
        "shortest_edge": 64,
        "longest_edge": 4096,
    }
    assert "max_pixels" not in FakeProcessor.loads[-1]
