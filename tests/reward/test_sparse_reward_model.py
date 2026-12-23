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

"""CPU contracts for the frozen three-view sparse reward scored through SGLang."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest
import torch
import yaml
from _fakes.recipe import reward_defaults, server_options
from _fakes.reward_protocols import sparse_protocol
from _fakes.sglang_server import FakeSglangServer
from omegaconf import OmegaConf
from PIL import Image

from rehearsal.rewards import RewardModelRequest, reward_backend
from rehearsal.rewards import common as common_module
from rehearsal.rewards import scoring as scoring_module
from rehearsal.rewards.config import normalize_reward_model_cfg
from rehearsal.rewards.protocol import message_images
from rehearsal.rewards.sglang.executor import SglangRewardExecutor
from rehearsal.rewards.sglang.http import SglangRewardError
from rehearsal.rewards.sparse import SparseBackend, SparseRewardModel

PROTOCOL = {**sparse_protocol("realworld"), "frames": "last"}
CAMERAS = tuple(PROTOCOL["images"]["cameras"])
PROMPT = PROTOCOL["prompt"]["user"]
_PROTOCOL_DIR = []


class _FakeTokenizer:
    padding_side = "right"

    def __call__(self, answer, add_special_tokens=False):
        del add_special_tokens
        return SimpleNamespace(input_ids={"1": [12], "0": [11]}[answer])


class _FakeProcessor:
    load_calls: ClassVar[list] = []

    def __init__(self):
        self.calls = []
        self.input_calls = []
        self.tokenizer = _FakeTokenizer()

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        instance = cls()
        cls.load_calls.append((path, kwargs))
        return instance

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        text = next(
            item["text"] for item in messages[0]["content"] if item["type"] == "text"
        )
        prefix = (
            "<think>\n\n</think>\n\n" if kwargs.get("enable_thinking") is False else ""
        )
        return f"USER:{text}:GEN{prefix}"

    def __call__(self, *, text, images, return_tensors, padding=False):
        assert return_tensors == "pt"
        self.input_calls.append({"text": text, "images": images})
        ids = torch.tensor([[1, 2, 4, 5, 6]] * len(text))
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


class _FakeExecutor:
    """A reward server client: [0, 1] digit scores from the mean pixel value
    of each chat's images."""

    instances: ClassVar[list] = []

    def __init__(self, cfg, *, prompt, adapter):
        self.render = lambda messages: adapter.render(prompt, messages)
        self.config = {
            "urls": list(cfg.server.urls),
            "batch_size": cfg.inference_micro_batch_size,
            "chat_template_kwargs": prompt.chat_template_kwargs,
            "mm_processor_kwargs": adapter.engine_processor_kwargs,
        }
        self.calls = []
        self.lifecycle = []
        _FakeExecutor.instances.append(self)

    def next_token_logprobs(self, messages, token_ids):
        assert token_ids == [11, 12]
        for chat in messages:
            self.render(chat)
        images = [message_images(chat) for chat in messages]
        self.calls.append({"messages": messages, "images": images})
        means = [
            np.mean([np.asarray(image).mean() / 255.0 for image in group])
            for group in images
        ]
        value = torch.tensor(means, dtype=torch.float32) * 10 - 5
        return torch.stack((-value / 2, value / 2), -1)

    def close(self):
        self.lifecycle.append("close")


@pytest.fixture(autouse=True)
def fake_runtime(monkeypatch):
    _FakeProcessor.load_calls.clear()
    _FakeExecutor.instances.clear()
    monkeypatch.setattr(common_module, "processor_class", lambda: _FakeProcessor)
    monkeypatch.setattr(scoring_module, "SglangRewardExecutor", _FakeExecutor)


@pytest.fixture(autouse=True)
def protocol_dir(tmp_path):
    _PROTOCOL_DIR[:] = [tmp_path]
    yield tmp_path
    _PROTOCOL_DIR.clear()


def write_protocol(**changes) -> str:
    """A protocol file: ``PROTOCOL`` with sections updated by ``changes``."""
    data = copy.deepcopy(PROTOCOL)
    for section, value in changes.items():
        if isinstance(value, dict) and isinstance(data.get(section), dict):
            data[section].update(value)
        else:
            data[section] = value
    directory = _PROTOCOL_DIR[0]
    path = directory / f"protocol{len(list(directory.glob('*.yaml')))}.yaml"
    path.write_text(yaml.safe_dump(data))
    return str(path)


def _cfg(protocol=None, **overrides):
    defaults = reward_defaults("sparse")
    reward = {
        **defaults,
        "model": {"path": "fake-checkpoint"},
        "server": {**defaults["server"], "urls": ["http://reward:8000"]},
        # A dict changes the test protocol; a string names a protocol file.
        "protocol": protocol
        if isinstance(protocol, str)
        else write_protocol(**(protocol or {})),
        "reward": "probability",
        "success_threshold": 0.5,
        "inference_micro_batch_size": 1,
    }
    reward.update(overrides)
    return OmegaConf.create(reward)


def _three_view_request() -> RewardModelRequest:
    """Give each final view a distinct color and each sample a distinct label."""
    frames = []
    for step in range(3):
        main = torch.zeros(2, 8, 8, 3, dtype=torch.uint8)
        left = main.clone()
        right = main.clone()
        if step < 2:
            # Sample zero's earlier frames succeed, but the final frame does not.
            main[0] = left[0] = right[0] = 255
        else:
            main[0], left[0], right[0] = 10, 20, 30
            main[1], left[1], right[1] = 180, 220, 255
        frames.append(
            {"images": {"head": main, "left_wrist": left, "right_wrist": right}}
        )
    return RewardModelRequest(
        embodiment="realworld",
        observations={},
        next_observations=frames,
        actions=torch.zeros(2, 3, 14),
        task_descriptions=["handover red block", "handover blue block"],
    )


def _twenty_frame_request(success_frame: int | None = 7) -> RewardModelRequest:
    frames = []
    for index in range(20):
        image = torch.empty(2, 240, 320, 3, dtype=torch.uint8)
        image[:] = torch.tensor([4, 20, 200])
        if index == success_frame:
            image[0] = torch.tensor([250, 255, 245])
        frames.append(
            {
                "images": {
                    "head": image,
                    "left_wrist": image.clone(),
                    "right_wrist": image.clone(),
                }
            }
        )
    return RewardModelRequest(
        embodiment="realworld",
        observations={},
        next_observations=frames,
        actions=torch.zeros(2, 20, 14),
        task_descriptions=["handover one", "handover two"],
    )


def test_registry_exposes_the_sparse_reward():
    cfg = OmegaConf.create({"reward_model": {"type": "sparse"}})
    assert isinstance(reward_backend(cfg), SparseBackend)
    for removed in ("qwen3_5_conditional_generation", "qwen3_5_sequence_classifier"):
        cfg.reward_model.type = removed
        with pytest.raises(ValueError, match=r"Unknown reward_model\.type"):
            reward_backend(cfg)


@pytest.mark.parametrize(
    ("section", "match"),
    [
        ({"backbone": "qwen3_5"}, "Unknown reward_model settings"),
        ({"model": {"path": "m", "family": "qwen"}}, "Unknown reward_model.model"),
        ({"model": {"path": None}}, "model.path"),
        ({"model": {"path": "m", "processor_path": "m"}}, "Unknown reward_model.model"),
        ({"server": {"port": 1}}, "Unknown reward_model.server"),
        ({"server": {"options": {"tensor_parallel_size": 2}}}, "server.options"),
    ],
)
def test_section_validation_rejects_model_and_server_mistakes(section, match):
    reward = OmegaConf.to_container(_cfg())
    reward.update(section)
    with pytest.raises(ValueError, match=match):
        normalize_reward_model_cfg(OmegaConf.create({"reward_model": reward}))


def test_section_validation_keeps_the_groups_server_options():
    reward = OmegaConf.to_container(_cfg())
    reward["max_length"] = 2048
    reward["server"] = {
        "urls": None,
        "gpus_per_server": 1,
        "options": server_options(
            "sparse", engine_args={"linear_attn_backend": "triton"}
        ),
    }
    cfg = OmegaConf.create(
        {
            "env": {"train": {"env_type": "realworld", "embodiment_path": None}},
            "reward_model": reward,
        }
    )
    normalize_reward_model_cfg(cfg)
    # No urls: the training launches the servers.
    assert OmegaConf.to_container(cfg.reward_model.server) == {
        "options": {
            "chunked_prefill_size": 8192,
            "cuda_graph": False,
            "release_weights": False,
            "timeout_seconds": 900,
            "engine_args": {"linear_attn_backend": "triton"},
        },
        "urls": None,
        "gpus_per_server": 1,
    }


@pytest.mark.parametrize(
    "removed",
    [
        {"trainable": True},
        {"enabled": True},
        {"use_reward_model": True},
        {"input_view": "head"},
        {"vllm_max_length": 2048},
        {"rubrics_path": "rubrics.json"},
        # Settings of the trained model now live in its protocol file.
        {"views": list(CAMERAS)},
        {"prompt_template": PROMPT},
        {"image_size": [240, 320]},
        {"swap_red_blue": False},
        {"frame_scope": "all_frames"},
        {"emit_terminations": True},
        {"enable_thinking": False},
        {"reward_output_mode": "binary"},
        {"success_reward_threshold": 0.5},
    ],
)
def test_section_validation_rejects_removed_and_rubric_keys(removed):
    reward = OmegaConf.to_container(_cfg(**removed))
    with pytest.raises(ValueError, match="Unknown reward_model settings"):
        normalize_reward_model_cfg(OmegaConf.create({"reward_model": reward}))


def test_constructor_connects_to_its_servers_and_loads_no_weights():
    model = SparseRewardModel(_cfg(inference_micro_batch_size=4))

    assert _FakeProcessor.load_calls == [
        ("fake-checkpoint", {"local_files_only": True, "trust_remote_code": False})
    ]
    (client,) = _FakeExecutor.instances
    assert client.config["urls"] == ["http://reward:8000"]
    assert client.config["batch_size"] == 4
    assert client.config["chat_template_kwargs"] == {"enable_thinking": False}
    assert model.positive_token_ids == [12] and model.negative_token_ids == [11]
    assert model.processor.tokenizer.padding_side == "left"
    assert not model.training and not model.train().training
    assert model.offload() == {}
    assert model.reload() == {}
    model.close()
    assert client.lifecycle == ["close"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"reward": "softmax"},
        {"success_threshold": 1.5},
        {"success_threshold": "0.5"},
        {"success_threshold": float("nan")},
        {"inference_micro_batch_size": 0},
        {"protocol": "missing_protocol"},
        {"protocol": "robodojo_toy"},
    ],
)
def test_section_validation_rejects_unsupported_settings(overrides):
    overrides = dict(overrides)
    protocol = overrides.pop("protocol", None)
    reward = OmegaConf.to_container(_cfg(protocol=protocol, **overrides))
    with pytest.raises(ValueError):
        normalize_reward_model_cfg(OmegaConf.create({"reward_model": reward}))


@pytest.mark.parametrize("reward_output_mode", ["binary", "probability"])
def test_last_frame_reward_and_success_threshold_are_independent(reward_output_mode):
    model = SparseRewardModel(_cfg(reward=reward_output_mode))
    output = model.score(_three_view_request())
    expected = torch.sigmoid(
        torch.tensor([20.0, (180.0 + 220.0 + 255.0) / 3]) / 255 * 10 - 5
    )

    torch.testing.assert_close(output.aux["probabilities"], expected)
    torch.testing.assert_close(output.rewards[:, :-1], torch.zeros(2, 2))
    torch.testing.assert_close(
        output.rewards[:, -1],
        expected if reward_output_mode == "probability" else torch.tensor([0.0, 1.0]),
    )
    assert output.terminations.tolist() == [[False, False, False], [False, False, True]]
    assert output.aux["frame_probabilities"].shape == (2, 1)
    assert output.metrics["scored_frame_count"] == 2
    assert [len(call["messages"]) for call in model.executor.calls] == [1, 1]


def test_reward_can_be_emitted_without_terminations():
    model = SparseRewardModel(
        _cfg(protocol={"aggregation": {"terminate_on_success": False}})
    )
    output = model.score(_three_view_request())
    assert output.terminations is None
    torch.testing.assert_close(output.rewards[:, -1], output.aux["probabilities"])


def test_prompt_contains_only_current_cameras_and_instruction():
    model = SparseRewardModel(_cfg())
    request = _three_view_request()
    request.observations = {"history": "must not appear"}
    request.next_observations[-1]["states"] = torch.full((2, 14), 123456)
    request.actions.fill_(123456)
    original_shape = request.next_observations[-1]["images"]["head"].shape

    model.score(request)

    assert len(model.processor.calls) == 2
    for index, (messages, kwargs) in enumerate(model.processor.calls):
        (message,) = messages
        assert message["role"] == "user"
        content = message["content"]
        assert [item["type"] for item in content] == ["image", "image", "image", "text"]
        assert content[-1]["text"] == PROMPT.format(
            instruction=request.task_descriptions[index]
        )
        assert kwargs == {
            "tokenize": False,
            "add_generation_prompt": True,
            "enable_thinking": False,
        }
    images = [group for call in model.executor.calls for group in call["images"]]
    assert [[image.size for image in group] for group in images] == [
        [(320, 240)] * 3
    ] * 2
    assert [[np.asarray(image).mean() for image in group] for group in images] == [
        [10, 20, 30],
        [180, 220, 255],
    ]
    assert request.next_observations[-1]["images"]["head"].shape == original_shape


@pytest.mark.parametrize("swap_red_blue", [False, True])
def test_reward_images_are_private_resized_copies(swap_red_blue):
    model = SparseRewardModel(
        _cfg(protocol={"images": {"swap_red_blue": swap_red_blue}})
    )
    array = np.zeros((256, 256, 3), dtype=np.uint8)
    array[..., 0] = 200
    array[..., 2] = 7
    source = Image.fromarray(array)

    (prepared,) = model._prepare_image_groups([[source]])

    rgb = array[..., ::-1] if swap_red_blue else array
    expected = Image.fromarray(np.ascontiguousarray(rgb)).resize(
        (320, 240), Image.Resampling.BILINEAR
    )
    np.testing.assert_array_equal(np.asarray(prepared[0]), np.asarray(expected))
    np.testing.assert_array_equal(np.asarray(source), array)


@pytest.mark.parametrize("micro_batch_size", [1, 3, 4])
def test_all_twenty_frames_use_sparse_any_success_and_terminate_the_chunk(
    micro_batch_size,
):
    model = SparseRewardModel(
        _cfg(
            protocol={"frames": "all", "images": {"swap_red_blue": True}},
            reward="binary",
            inference_micro_batch_size=micro_batch_size,
        )
    )
    request = _twenty_frame_request()
    output = model.score(request)

    assert output.rewards[0, -1] == 1 and output.rewards[0, :-1].sum() == 0
    assert output.rewards[1].sum() == 0
    assert output.terminations[0].all() and not output.terminations[1].any()
    assert output.aux["frame_probabilities"].shape == (2, 20)
    assert output.metrics["scored_frame_count"] == 40
    assert output.aux["best_frame_indices"][0] == 7
    assert sum(len(call["messages"]) for call in model.executor.calls) == 40
    first = model.executor.calls[0]["images"][0][0]
    assert first.getpixel((0, 0)) == (200, 20, 4)
    head = request.next_observations[0]["images"]["head"]
    assert head[0, 0, 0].tolist() == [4, 20, 200]


def test_probability_exactly_half_is_success(monkeypatch):
    model = SparseRewardModel(_cfg(reward="binary"))
    monkeypatch.setattr(
        model.executor,
        "next_token_logprobs",
        lambda messages, token_ids: torch.zeros(len(messages), 2),
    )
    output = model.score(_three_view_request())
    assert output.rewards[:, -1].tolist() == [1.0, 1.0]


def test_views_select_cameras_by_name_in_the_configured_order():
    """Any embodiment chooses its cameras by name, in its prompt's order."""
    model = SparseRewardModel(
        _cfg(protocol={"images": {"cameras": ["right_wrist", "head"]}})
    )
    assert model.views == ("right_wrist", "head")
    request = _three_view_request()
    model.score(request)
    groups = [group for call in model.executor.calls for group in call["images"]]
    # Final-frame colours per sample: head 10/180, right_wrist 30/255.
    assert [[np.asarray(image).mean() for image in group] for group in groups] == [
        [30, 10],
        [255, 180],
    ]


def test_unknown_camera_fails_before_scoring():
    model = SparseRewardModel(_cfg(protocol={"images": {"cameras": ["head", "top"]}}))
    with pytest.raises(ValueError, match="no camera 'top'"):
        model.score(_three_view_request())
    assert not model.executor.calls


@pytest.mark.parametrize("missing", ["left_wrist", "right_wrist"])
def test_missing_views_fail_before_scoring(missing):
    model = SparseRewardModel(_cfg())
    request = _three_view_request()
    del request.next_observations[-1]["images"][missing]
    with pytest.raises(ValueError, match=f"no camera '{missing}'"):
        model.score(request)
    assert not model.executor.calls


def test_servers_score_the_protocol_chats(monkeypatch):
    monkeypatch.setattr(scoring_module, "SglangRewardExecutor", SglangRewardExecutor)
    server = FakeSglangServer()
    try:
        model = SparseRewardModel(
            _cfg(server={"urls": [server.url], "options": server_options("sparse")})
        )
        server.prompt_tokens = [1, 2, 4, 5, 6]  # What the local processor gives.
        output = model.score(_three_view_request())
        # The prompt check runs once, before the first micro-batch.
        assert server.paths() == ["/generate"] * 3
        body = server.requests[1][1]
        # The chat is rendered here, with the protocol's template arguments.
        assert body["text"].startswith("USER:") and "handover red block" in body["text"]
        assert body["text"].endswith("<think>\n\n</think>\n\n")
        assert len(body["image_data"]) == 3
        assert body["token_ids_logprob"] == [11, 12]
        # Fake logprobs: token / 10 + 3 images, so yes - no = 0.1.
        expected = torch.sigmoid(torch.tensor(0.1))
        assert torch.allclose(output.rewards[:, -1], expected.expand(2))
        server.prompt_tokens = [9]
        changed = SparseRewardModel(
            _cfg(server={"urls": [server.url], "options": server_options("sparse")})
        )
        with pytest.raises(SglangRewardError, match="tokenizes the protocol's prompt"):
            changed.score(_three_view_request())
    finally:
        server.close()
