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

"""Qwen critic replay, gradients, loading and real tiny-model compatibility."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from _fakes.qwen_critic import (
    VIEWS,
    TinyBackbone,
    TinyProcessor,
    critic,
    local_qwen_assets,
    observations,
)
from PIL import Image
from torch import nn

from rehearsal.critics.qwen.config import CriticConfig
from rehearsal.critics.qwen.model import (
    QwenDistributionalCritic,
)
from rehearsal.training.losses import distributional_value_terms


#: The realworld embodiment's ``actor.model.critic.views``: camera -> label.
def _critic(**kwargs):
    return critic(**kwargs)


def _observation(batch=2, *, size=(240, 320)):
    return observations(batch, size=size)


@pytest.mark.parametrize("bins", [2, 201])
def test_value_head_is_reproducible_without_advancing_worker_rng(bins):
    config = CriticConfig(
        views=VIEWS, state_dim=14, max_length=12, num_bins=bins, init_seed=73
    )
    weights = TinyBackbone().state_dict()

    def replica(worker_seed, cfg):
        backbone = TinyBackbone()
        backbone.load_state_dict(weights)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(worker_seed)
            before = torch.get_rng_state()
            model = QwenDistributionalCritic(cfg, backbone, TinyProcessor()).eval()
            assert torch.equal(before, torch.get_rng_state())
        return model

    first = replica(156, config)
    second = replica(939, config)
    torch.testing.assert_close(
        first.value_head.state_dict(), second.value_head.state_dict(), rtol=0, atol=0
    )
    obs = _observation()
    _, a = first.predict(obs, obs["states"])
    _, b = second.predict(obs, obs["states"])
    assert torch.equal(a["values"], b["values"])
    other = replica(156, replace(config, init_seed=74))
    assert not torch.equal(
        first.value_head.projection.weight, other.value_head.projection.weight
    )


@pytest.mark.parametrize("freeze", [True, False])
def test_qwen_owns_sharding_and_backbone_recomputation(freeze):
    model = _critic(freeze=freeze)
    assert model.shard_units() == [model.backbone, model.value_head]
    model.backbone.gradient_checkpointing_enable = Mock()
    model.backbone.gradient_checkpointing_disable = Mock()
    model.gradient_checkpointing_enable()
    if freeze:
        model.backbone.gradient_checkpointing_enable.assert_not_called()
    else:
        model.backbone.gradient_checkpointing_enable.assert_called_once_with(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    model.gradient_checkpointing_disable()
    model.backbone.gradient_checkpointing_disable.assert_called_once_with()


def test_binary_value_matches_sigmoid_and_bce_for_hard_and_soft_targets():
    targets = torch.tensor([0.0, 1.0, 0.5, 0.372, -0.2, 1.495])
    model, obs = _critic(bins=2), _observation(batch=len(targets))
    output = model(model.prepare_inputs(obs, obs["states"]))
    logits = output["value_logits"]
    values = output["values"].flatten()
    log_odds = logits[:, 1] - logits[:, 0]
    torch.testing.assert_close(values, log_odds.sigmoid())

    terms = distributional_value_terms(logits, output["value_support"], targets, values)
    clipped = targets.clamp(0, 1)
    assert torch.equal(terms.target_clipped, targets != clipped)
    metrics = terms.metrics(torch.full_like(targets, 1 / len(targets)))
    assert metrics["train/value_target_clip_fraction"] == pytest.approx(2 / 6)

    bce = nn.functional.binary_cross_entropy_with_logits(
        log_odds, clipped, reduction="none"
    )
    torch.testing.assert_close(terms.loss, bce)
    torch.testing.assert_close(
        torch.autograd.grad(terms.loss.sum(), logits)[0],
        torch.autograd.grad(bce.sum(), logits)[0],
    )


def test_native_rgb_instruction_and_replay_order_are_preserved():
    model, obs = _critic(), _observation()
    state = obs["states"]
    inputs = model.prepare_inputs(obs, state)
    assert all(v.shape[0] == 2 for v in inputs.values())
    assert inputs["input_ids"].shape == (2, 12)
    assert inputs["pixel_values"].dtype == torch.bfloat16
    assert torch.equal(
        model.processor.views[0],
        torch.tensor([[20.0, 0.0, 0.0], [21.0, 1.0, 1.0], [22.0, 2.0, 2.0]]),
    )
    assert (
        obs["task_descriptions"][1]
        in model.processor.messages[1][0]["content"][-1]["text"]
    )
    with torch.no_grad():
        original = model(inputs)["values"]
        # Same stack/flatten/permutation semantics as the rollout/actor pipeline.
        replay = {
            k: torch.stack([v, v]).flatten(0, 1)[[3, 0, 2, 1]]
            for k, v in inputs.items()
        }
        result = model(replay)["values"]
    torch.testing.assert_close(result, original[[1, 0, 0, 1]])
    state.zero_()
    assert inputs["state"].any()  # Independent replay storage.


def test_last_valid_pooling_ignores_padding_even_with_holes():
    model, obs = _critic(proprio=False), _observation()
    inputs = model.prepare_inputs(obs, obs["states"])
    mask = inputs["attention_mask"]
    mask[:] = 0
    mask[0, [0, 3, 7]] = 1
    mask[1, [2, 5]] = 1
    output = model(inputs)
    embedding = model.backbone.embedding(inputs["input_ids"])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        vision = model.backbone.vision(inputs["pixel_values"].float().mean(1) / 255)
    expected = model.value_head(
        embedding[torch.arange(2), torch.tensor([7, 5])] + vision
    )
    torch.testing.assert_close(output["values"], expected["values"])
    inputs["input_ids"][~mask.bool()] = 31
    torch.testing.assert_close(model(inputs)["values"], output["values"])


def test_input_longer_than_max_length_is_rejected_not_truncated():
    model, obs = _critic(), _observation()
    model.processor.length = 13
    with pytest.raises(ValueError, match="truncation is forbidden"):
        model.prepare_inputs(obs, obs["states"])


def test_critic_resizes_native_cameras_with_pil_bilinear_and_keeps_its_size():
    generator = np.random.default_rng(0)
    head = generator.integers(0, 256, (2, 480, 640, 3), dtype=np.uint8)
    wrist = generator.integers(0, 256, (2, 240, 320, 3), dtype=np.uint8)
    obs = _observation()
    obs["images"]["head"] = torch.from_numpy(head.copy())
    obs["images"]["left_wrist"] = torch.from_numpy(wrist.copy())
    model = _critic()
    assert model.critic_config.image_size == (240, 320)

    _, _, groups = model._prepare_inputs(obs, obs["states"])

    for index, group in enumerate(groups):
        assert [image.size for image in group] == [(320, 240)] * 3
        expected = Image.fromarray(head[index]).resize(
            (320, 240), Image.Resampling.BILINEAR
        )
        np.testing.assert_array_equal(np.asarray(group[0]), np.asarray(expected))
        np.testing.assert_array_equal(np.asarray(group[1]), wrist[index])
    # The shared observation keeps its native cameras.
    np.testing.assert_array_equal(obs["images"]["head"].numpy(), head)
    np.testing.assert_array_equal(obs["images"]["left_wrist"].numpy(), wrist)


def test_prompt_labels_and_images_follow_the_configured_view_order():
    order = ("right_wrist", "head", "left_wrist")
    model = _critic(views={camera: VIEWS[camera] for camera in order})
    obs = _observation()
    model.prepare_inputs(obs, obs["states"])
    for messages in model.processor.messages:
        labels = [
            item["text"]
            for item in messages[0]["content"][:-1]
            if item["type"] == "text"
        ]
        assert labels == [VIEWS[camera] + ":" for camera in order]
    assert torch.equal(
        model.processor.views[0],
        torch.tensor([[22.0, 2.0, 2.0], [20.0, 0.0, 0.0], [21.0, 1.0, 1.0]]),
    )


@pytest.mark.parametrize("missing", ["head", "right_wrist"])
def test_missing_camera_is_rejected(missing):
    model, obs = _critic(), _observation()
    del obs["images"][missing]
    with pytest.raises(ValueError, match=f"no camera '{missing}'"):
        model.prepare_inputs(obs, obs["states"])


@pytest.mark.parametrize("size", [(240, 320), (480, 640)])
def test_real_qwen_processor_fixed_three_view_replay(size):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import (
        PreTrainedTokenizerFast,
        Qwen2VLImageProcessor,
        Qwen3VLProcessor,
    )
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import (
        Qwen3VLVideoProcessor,
    )

    vocabulary = {
        "[UNK]": 0,
        "[PAD]": 1,
        "<|image_pad|>": 2,
        "<|video_pad|>": 3,
        "<|vision_start|>": 4,
        "<|vision_end|>": 5,
    }
    tokenizer = Tokenizer(models.WordLevel(vocab=vocabulary, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="[UNK]",
        pad_token="[PAD]",
        additional_special_tokens=list(vocabulary)[2:],
    )
    template = "{% for m in messages %}{% for c in m['content'] %}{% if c['type'] == 'image' %}<|vision_start|><|image_pad|><|vision_end|>{% else %}{{ c['text'] }} {% endif %}{% endfor %}{% endfor %}"
    model = _critic()
    model.processor = Qwen3VLProcessor(
        image_processor=Qwen2VLImageProcessor(
            patch_size=16, temporal_patch_size=2, merge_size=2
        ),
        video_processor=Qwen3VLVideoProcessor(),
        tokenizer=tokenizer,
        chat_template=template,
    )
    model.critic_config = replace(model.critic_config, max_length=1024)
    obs = _observation(size=size)
    inputs = model.prepare_inputs(obs, obs["states"])
    assert inputs["pixel_values"].shape == (2, 960, 1536)
    torch.testing.assert_close(
        inputs["image_grid_thw"], torch.tensor([[[1, 16, 20]] * 3] * 2)
    )
    assert inputs["input_ids"].shape == (2, 1024)
    assert inputs["input_ids"].eq(2).sum(-1).tolist() == [240, 240]
    assert inputs["mm_token_type_ids"].sum(-1).tolist() == [240, 240]
    assert not inputs["attention_mask"][:, -1].any()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_checkpoint_loads_the_backbone_in_the_requested_dtype(
    tmp_path, monkeypatch, dtype
):
    """bf16_mixed loads FP32 critic master weights; bfloat16 loads bf16."""
    import transformers

    loaded = {}

    def load(root, **kwargs):
        loaded.update(kwargs)
        return TinyBackbone(), {}

    monkeypatch.setattr(transformers.Qwen3_5Model, "from_pretrained", load)
    monkeypatch.setattr(
        transformers.AutoProcessor,
        "from_pretrained",
        lambda *args, **kwargs: TinyProcessor(),
    )
    monkeypatch.setattr(
        "rehearsal.critics.qwen.fsdp.adapt_qwen_vision", lambda backbone: None
    )
    config = CriticConfig(
        model_path=local_qwen_assets(tmp_path / "qwen"),
        views=dict(VIEWS),
        state_dim=14,
    )
    QwenDistributionalCritic.from_local_checkpoint(config, dtype=dtype)
    assert loaded["dtype"] is dtype


@pytest.mark.parametrize("available", [True, False])
def test_the_vision_tower_can_attend_with_flash_attention_3(
    tmp_path, monkeypatch, available
):
    import transformers
    import transformers.utils

    backbone = TinyBackbone()
    backbone.visual = SimpleNamespace(
        config=SimpleNamespace(_attn_implementation="sdpa")
    )
    monkeypatch.setattr(
        transformers.Qwen3_5Model,
        "from_pretrained",
        lambda root, **kwargs: (backbone, {}),
    )
    monkeypatch.setattr(
        transformers.AutoProcessor,
        "from_pretrained",
        lambda *args, **kwargs: TinyProcessor(),
    )
    monkeypatch.setattr(
        "rehearsal.critics.qwen.fsdp.adapt_qwen_vision", lambda backbone: None
    )
    monkeypatch.setattr(
        transformers.utils, "is_flash_attn_3_available", lambda: available
    )
    config = CriticConfig(
        model_path=local_qwen_assets(tmp_path / "qwen"),
        views=dict(VIEWS),
        state_dim=14,
        vision_attn_implementation="flash_attention_3",
    )
    if not available:
        with pytest.raises(ValueError, match="flash_attn_3"):
            QwenDistributionalCritic.from_local_checkpoint(config, dtype=torch.float32)
        return
    QwenDistributionalCritic.from_local_checkpoint(config, dtype=torch.float32)
    assert backbone.visual.config._attn_implementation == "flash_attention_3"


def test_the_prompt_names_the_window_subtask_only_when_configured():
    model, obs = _critic(), _observation()
    obs["subtask_descriptions"] = ["T/Open/execute (goal: open it)", "T/Pick (goal: x)"]
    model.prepare_inputs(obs, obs["states"])
    assert "Subtask" not in model.processor.messages[0][0]["content"][-1]["text"]
    model.critic_config = replace(model.critic_config, subtask=True)
    model.prepare_inputs(obs, obs["states"])
    texts = [m[0]["content"][-1]["text"] for m in model.processor.messages[2:]]
    assert texts[1].startswith(
        "Task: Move object 1.\nSubtask: T/Pick (goal: x)\nEstimate"
    )
    del obs["subtask_descriptions"]
    with pytest.raises(KeyError, match="subtask_descriptions"):
        model.prepare_inputs(obs, obs["states"])
