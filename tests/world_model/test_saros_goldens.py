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

"""CPU checks against saved training outputs for Saros inference on mixed batches."""

from __future__ import annotations

import dataclasses
import functools
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file

from rehearsal.world_models.saros.models import wan_video_dit as packing
from rehearsal.world_models.saros.models.action_conditioner import (
    SarosActionConditioner,
    SarosActionConfig,
)
from rehearsal.world_models.saros.models.state_conditioner import (
    SarosStateConditioner,
    SarosStateConfig,
)
from rehearsal.world_models.saros.serving import layouts

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "saros"
HEADS, HEAD_DIM = 4, 32


@functools.cache
def _goldens():
    return json.loads((FIXTURES / "goldens.json").read_text()), load_file(
        str(FIXTURES / "goldens.safetensors")
    )


def _flatten(path: str, value: Any):
    if dataclasses.is_dataclass(value):
        children = [(f.name, getattr(value, f.name)) for f in dataclasses.fields(value)]
    elif isinstance(value, Mapping):
        children = value.items()
    elif isinstance(value, (tuple, list)):
        children = enumerate(value)
    else:
        yield path, value
        return
    for key, item in children:
        yield from _flatten(f"{path}/{key}", item)


def assert_goldens(topic, outputs):
    stored, tensors = _goldens()
    expected = {
        key: value for key, value in tensors.items() if key.startswith(topic + "/")
    }
    for key, value in stored["values"].items():
        if key.startswith(topic + "/"):
            expected.update(_flatten(key, value))
    actual = dict(_flatten(topic, outputs))
    assert actual.keys() == expected.keys()
    for key, value in actual.items():
        if isinstance(value, torch.Tensor):
            if value.is_complex():
                value = torch.view_as_real(value)
            if value.is_floating_point():
                tolerance = (
                    {"rtol": 1.6e-2, "atol": 1e-5}
                    if value.dtype == torch.bfloat16
                    else {"rtol": 1e-5, "atol": 1e-6}
                )
            else:
                tolerance = {"rtol": 0, "atol": 0}
            torch.testing.assert_close(
                value, expected[key], **tolerance, msg=lambda msg: f"{key} {msg}"
            )
        else:
            assert value == expected[key], key


def test_packing_matches_training():
    inputs = _goldens()[0]["inputs"]["packing"]
    cu_seqlens, max_seqlen = packing.packed_seq_params([3, 1, 4])
    sequence = packing.PackedSequence.from_lengths(
        [12, 5], action_lens=[8, 4], view_lens=[6, 6, 5], text_lens=[3, 2, 7]
    )
    outputs = {
        "packed_seq_params": {"cu_seqlens": cu_seqlens, "max_seqlen": max_seqlen},
        "sequence": sequence,
        "sequence_host_cache": sequence._host_cache,
        "modulation_layout": packing.PackedModulationLayout.from_grids(
            [(2, 2, 3), (2, 1, 2), (3, 2, 2)], [0, 0, 1], [2, 3]
        ),
    }
    for name, mask in (
        ("all", None),
        ("prefix", torch.tensor([[True] * 8 + [False] * 4])),
        ("none", torch.zeros(1, 12) > 0),
    ):
        outputs[f"action_layout/{name}"] = (
            packing.PackedActionLayout.from_full_sample_mask([12, 5], [8, 4], mask)
        )
    for dim in (24, 64, 128):
        tables = packing.precompute_freqs_cis_3d(dim)
        outputs[f"rope/{dim}"] = [table[inputs["rope_rows"]] for table in tables]
    packed = packing.packed_rope_freqs(
        packing.precompute_freqs_cis_3d(128), [(3, 5, 4), (2, 3, 3)]
    )
    outputs["packed_rope"] = packed[::4]
    outputs["sinusoidal"] = packing.sinusoidal_embedding_1d(
        256, torch.tensor([0.0, 0.25, 3.0, 999.0])
    )
    generator = torch.Generator().manual_seed(inputs["seed"])

    def tokens(lengths):
        return torch.cat(
            [torch.randn(1, n, HEADS * HEAD_DIM, generator=generator) for n in lengths],
            dim=1,
        )

    queries, keys, values = tokens((6, 3, 8)), tokens((2, 5, 1)), tokens((2, 5, 1))
    query_cu, _ = packing.packed_seq_params([6, 3, 8])
    key_cu, _ = packing.packed_seq_params([2, 5, 1])
    outputs["attention"] = packing.reference_attention(
        *(x.unflatten(-1, (HEADS, HEAD_DIM)) for x in (queries, keys, values)),
        query_cu,
        key_cu,
    )
    assert_goldens("packing", outputs)


class _Block:
    """The two members of a DiT block an action plan reads."""

    def __init__(self, scale: float, gate: bool = True) -> None:
        self.action_cross_gate = torch.tensor(0.5) if gate else None
        self.scale = scale

    def prepare_action_kv(self, tokens):
        return tokens * self.scale, tokens + self.scale


def test_layouts_match_training():
    buckets = layouts.text_buckets(512)
    outputs = {
        "text_buckets": [layouts.text_buckets(n) for n in (16, 64, 100, 512, 1000)],
        "recompile_budget": [
            layouts.recompile_budget(3, n) for n in (16, 64, 100, 512, 1000)
        ],
        "text_bucket_layout": [
            [
                layouts.text_bucket_layout(boundaries, buckets, forced)
                for forced in (None, 64, 256)
            ]
            for boundaries in (
                [0, 10, 30],
                [0, 5, 200],
                [0, 500, 600],
                [0, 600],
                [0, 1, 2, 3],
            )
        ],
    }
    tokens = torch.randn(1, 5, 3, generator=torch.Generator().manual_seed(2))
    outputs["pad_tokens"] = [layouts.pad_tokens(tokens, total) for total in (3, 5, 9)]
    blocks = [_Block(1.0), _Block(-0.5)]
    for name, mask in (
        ("all", None),
        ("masked", torch.tensor([[False] * 4 + [True, False] * 4])),
    ):
        packed = packing.PackedSequence.from_lengths([5, 7], action_lens=[4, 8])
        layout = packing.PackedActionLayout.from_full_sample_mask([5, 7], [4, 8], mask)
        compact = layout.compact(
            torch.randn(1, 12, 3, generator=torch.Generator().manual_seed(1))
        )
        plan = layouts.action_plan(blocks, compact, None, packed, layout)
        outputs[f"action_plan/{name}"] = {"layout": plan.layout, "kv": plan.kv}
    assert_goldens("layouts", outputs)


def _random_weights(module, generator):
    """Normal random values for every entry of ``module``'s state dict, in order."""
    module.load_state_dict(
        {
            name: torch.randn(value.shape, generator=generator)
            for name, value in module.state_dict().items()
        },
        strict=True,
    )


@pytest.mark.parametrize("visibility", ["causal_prefix", "full_sample"])
@torch.no_grad()
def test_action_conditioner_matches_training(visibility):
    topic = f"conditioners/action/{visibility}"
    inputs = _goldens()[0]["inputs"][topic]
    config = inputs["config"].copy()
    config["injection"] += "_v2"
    config["visibility"] += "_v1"
    conditioner = SarosActionConditioner(32, SarosActionConfig.from_value(config))
    generator = torch.Generator().manual_seed(inputs["seed"])
    _random_weights(conditioner, generator)
    cases = {
        "fps": (
            3,
            torch.ones(2, 8, dtype=torch.bool),
            None,
            torch.tensor([10.0, 15.0]),
        ),
        "stamped": (
            3,
            torch.tensor([[True] * 4 + [False] * 4, [False] * 7 + [True]]),
            torch.rand(2, 8, generator=generator).cumsum(1),
            None,
        ),
        "default": (2, None, None, 7.5),
    }
    outputs = {}
    for name, (latent_length, mask, timestamps, fps) in cases.items():
        actions = torch.randn(2, 4 * (latent_length - 1), 6, generator=generator)
        for gate in (False, True):
            outputs[f"{name}/{gate}"] = conditioner(
                actions,
                mask,
                torch.tensor([3, 1]),
                timestamps,
                latent_length,
                fps,
                apply_modulation_gate=gate,
            )
    assert_goldens(topic, outputs)


@torch.no_grad()
def test_state_conditioner_matches_training():
    inputs = _goldens()[0]["inputs"]["conditioners/state"]
    conditioner = SarosStateConditioner(
        32,
        SarosStateConfig(
            max_state_dim=inputs["max_state_dim"],
            max_embodiments=inputs["max_embodiments"],
        ),
    )
    generator = torch.Generator().manual_seed(inputs["seed"])
    _random_weights(conditioner, generator)
    states = torch.randn(9, 8, generator=generator)
    mask = torch.rand(9, 8, generator=generator) > 0.3
    ids = torch.tensor([0] * 4 + [3] * 5)
    times = torch.rand(9, generator=generator).cumsum(0)
    embedded = conditioner(states, mask, ids, times)
    time_embeddings = torch.randn(9, 32, generator=generator)
    assert_goldens(
        "conditioners/state",
        {"embedded": embedded, "head": conditioner.head(embedded, time_embeddings)},
    )


@pytest.fixture
def sglang_cpu(monkeypatch):
    from _fakes import sglang_standalone

    monkeypatch.setenv("SGLANG_DIFFUSION_PLATFORM_OVERRIDE", "cpu")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    pytest.importorskip("sglang.multimodal_gen")
    state = sglang_standalone.module_state()
    try:
        sglang_standalone.init_single_process()
        yield sglang_standalone
    finally:
        sglang_standalone.restore_module_state(state)


MODEL_DIM = 96
NUM_HEADS = 4
IN_DIM = 4
TEXT_DIM = 12
STATE_DIM = 16
NUM_LAYERS = 2


def hf_config(*, actions=True, state=True, visibility="full_sample"):
    """The DiT ``config.json`` of a tiny joint checkpoint (sidecar format names)."""
    return {
        "patch_size": [1, 2, 2],
        "num_attention_heads": NUM_HEADS,
        "attention_head_dim": MODEL_DIM // NUM_HEADS,
        "in_channels": IN_DIM,
        "out_channels": IN_DIM,
        "text_dim": TEXT_DIM,
        "freq_dim": 16,
        "ffn_dim": 2 * MODEL_DIM,
        "num_layers": NUM_LAYERS,
        "eps": 1e-6,
        "saros_action_config": {
            "max_action_dim": 8,
            "max_embodiments": 4,
            "model_hidden_dim": MODEL_DIM,
            "action_hidden_dim": 8,
            "injection": "dual_v2",
            "visibility": visibility + "_v1",
        }
        if actions
        else None,
        "saros_state_config": {"max_state_dim": STATE_DIM, "max_embodiments": 4}
        if state
        else None,
    }


def tiny_dit(sglang_cpu, topic):
    from rehearsal.world_models.saros.serving import dit

    options = _goldens()[0]["inputs"][topic]
    config = hf_config(
        actions=options.get("actions", True),
        visibility=options.get("visibility", "full_sample"),
    )
    arch = dit.SarosWanVideoConfig()
    arch.update_model_arch(config)
    model = dit.SarosWanTransformer3DModel(arch, config).float().eval()
    generator = torch.Generator().manual_seed(options["weights_seed"])
    model.load_state_dict(
        {
            name: 0.2 * torch.randn(value.shape, generator=generator)
            for name, value in model.state_dict().items()
        },
        strict=True,
    )
    return sglang_cpu.use_reference_ops(model)


class Sample:
    """One explicit-view batch member and its conditioning."""

    def __init__(self, frames, height, width, *, condition, embodiment, seed, views):
        generator = torch.Generator().manual_seed(seed)
        self.latent = torch.randn(
            views, IN_DIM, frames, height, width, generator=generator
        )
        self.latent_length = frames
        self.condition_latents = condition
        self.timestep = torch.tensor(0.3 + 0.1 * seed)
        transitions = 4 * (frames - 1)
        self.actions = torch.randn(transitions, 6, generator=generator)
        self.action_valid_mask = torch.ones(transitions, dtype=torch.bool)
        self.action_valid_mask[-1] = False
        self.action_timestamps = torch.arange(1, transitions + 1, dtype=torch.float32)
        self.embodiment = embodiment
        self.fps = 10.0
        self.states = torch.randn(transitions + 1, STATE_DIM, generator=generator)
        self.state_valid_mask = torch.zeros(
            transitions + 1, STATE_DIM, dtype=torch.bool
        )
        self.state_valid_mask[:, : 8 + embodiment] = True
        self.state_timestamps = torch.arange(transitions + 1).float() / self.fps
        self.context = [
            torch.randn(2 + view, TEXT_DIM, generator=generator)
            for view in range(views)
        ]
        self.state_context = torch.randn(3 + embodiment, TEXT_DIM, generator=generator)
        self.view_embeddings = torch.randn(views, MODEL_DIM, generator=generator)


def two_samples():
    return [
        Sample(3, 5, 7, condition=2, embodiment=1, seed=1, views=1),
        Sample(4, 4, 6, condition=1, embodiment=2, seed=2, views=3),
    ]


def inputs(samples, *, text=True, actions=True, views=True):
    """Ragged ``forward`` arguments of ``samples``."""
    values = {
        "x": [s.latent for s in samples],
        "timestep": [s.timestep for s in samples],
        "context": [s.context for s in samples] if text else None,
        "state_context": [s.state_context for s in samples] if text else None,
        "view_embeddings": [s.view_embeddings for s in samples] if views else None,
        "embodiment_id": [s.embodiment for s in samples],
        "condition_latent_length": [s.condition_latents for s in samples],
        "fps": [s.fps for s in samples],
        "states": [s.states for s in samples],
        "state_valid_mask": [s.state_valid_mask for s in samples],
        "state_timestamps": [s.state_timestamps for s in samples],
        "condition_state_length": [4 * (s.condition_latents - 1) + 1 for s in samples],
    }
    if actions:
        values.update(
            actions=[s.actions for s in samples],
            action_valid_mask=[s.action_valid_mask for s in samples],
            action_timestamps=[s.action_timestamps for s in samples],
        )
    return values


def dense_inputs(samples):
    """Dense ``forward`` arguments of equally shaped ``samples``, as a rollout sends them."""

    def stack(name):
        return torch.stack([getattr(s, name) for s in samples])

    return {
        "x": stack("latent"),
        "timestep": stack("timestep"),
        "context": tuple(tuple(s.context) for s in samples),
        "state_context": tuple(s.state_context for s in samples),
        "view_embeddings": stack("view_embeddings"),
        "actions": stack("actions"),
        "action_valid_mask": stack("action_valid_mask"),
        "embodiment_id": torch.tensor([s.embodiment for s in samples]),
        "action_timestamps": stack("action_timestamps"),
        "condition_latent_length": samples[0].condition_latents,
        "fps": torch.tensor([s.fps for s in samples]),
        "states": stack("states"),
        "state_valid_mask": stack("state_valid_mask"),
        "state_timestamps": stack("state_timestamps"),
        "condition_state_length": 4 * (samples[0].condition_latents - 1) + 1,
    }


def action_kv_cache(model, arguments, latent_length):
    tokens, _ = model.prepare_action_condition(
        actions=arguments["actions"],
        action_valid_mask=arguments["action_valid_mask"],
        embodiment_id=arguments["embodiment_id"],
        action_timestamps=arguments["action_timestamps"],
        latent_length=latent_length,
        fps=arguments["fps"],
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    return model.prepare_action_kv_cache(tokens)


def run(model, arguments, **overrides):
    with torch.no_grad():
        return model(**{**arguments, **overrides})


def prediction(output) -> dict:
    return {modality: output[modality] for modality in ("video", "state")}


def three_samples():
    samples = [
        Sample(3, 5, 7, condition=2, embodiment=1, seed=4, views=2),
        Sample(4, 6, 4, condition=1, embodiment=3, seed=5, views=1),
        Sample(4, 4, 6, condition=3, embodiment=0, seed=6, views=3),
    ]
    samples[1].action_valid_mask[:] = False
    samples[2].action_valid_mask[::3] = False
    return samples


def ragged_outputs(model) -> dict:
    """Predictions of ragged batches, with and without text and view embeddings."""
    outputs = {}
    for name, samples, options in (
        ("two", two_samples(), {}),
        ("three", three_samples(), {}),
        ("three_plain", three_samples(), {"text": False, "views": False}),
    ):
        outputs[name] = prediction(run(model, inputs(samples, **options)))
    # A separate state noise level, and a forced text bucket.
    arguments = inputs(three_samples())
    arguments["state_timestep"] = [
        torch.tensor(0.9),
        torch.tensor(0.1),
        torch.tensor(0.5),
    ]
    with model.forced_text_bucket(256):
        outputs["state_timestep"] = prediction(run(model, arguments))
    return outputs


def rollout_outputs(model) -> dict:
    """The action K/V cache and two cached rollout steps of a dense batch."""
    samples = [
        Sample(4, 4, 6, condition=2, embodiment=1, seed=11, views=3),
        Sample(4, 4, 6, condition=2, embodiment=2, seed=12, views=3),
    ]
    samples[1].action_valid_mask[4:] = False
    arguments = dense_inputs(samples)
    cache = action_kv_cache(model, arguments, 4)
    outputs = {"action_kv_cache": cache}
    with model.rollout_cache():
        for timestep in (0.9, 0.5):
            step = {**arguments, "timestep": torch.full((2,), timestep)}
            outputs[f"step/{timestep}"] = prediction(
                run(model, step, action_kv_cache=cache)
            )
    return outputs


@pytest.mark.parametrize("visibility", ["full_sample", "causal_prefix"])
def test_ragged_dit_matches_training(visibility, sglang_cpu):
    topic = f"dit/ragged/{visibility}"
    assert_goldens(topic, ragged_outputs(tiny_dit(sglang_cpu, topic)))


def test_cached_rollout_matches_training(sglang_cpu):
    assert_goldens("dit/rollout", rollout_outputs(tiny_dit(sglang_cpu, "dit/rollout")))


def test_actionless_dit_matches_training(sglang_cpu):
    model = tiny_dit(sglang_cpu, "dit/actionless")
    assert_goldens(
        "dit/actionless", prediction(run(model, inputs(two_samples(), actions=False)))
    )


#: The step counts and shifts the Saros goldens cover.
SCHEDULE_STEPS = (1, 2, 3, 4, 10, 20, 25, 30, 50)
SCHEDULE_SHIFTS = (1.0, 3.0, 5.0, 7.0)


def step_inputs(steps: int, shift: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The bf16 ``(sample, velocity)`` of one Euler step, drawn from the case."""
    generator = torch.Generator().manual_seed(100 * steps + int(shift))
    return tuple(
        torch.randn(64, 3, generator=generator, dtype=torch.bfloat16) for _ in range(2)
    )


@pytest.mark.parametrize("steps", SCHEDULE_STEPS)
@pytest.mark.parametrize("shift", SCHEDULE_SHIFTS)
def test_sglang_schedule_matches_training(steps, shift, monkeypatch):
    monkeypatch.setenv("SGLANG_DIFFUSION_PLATFORM_OVERRIDE", "cpu")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    pytest.importorskip("sglang.multimodal_gen")
    from sglang.multimodal_gen.runtime.models.schedulers.scheduling_flow_match_euler_discrete import (
        FlowMatchEulerDiscreteScheduler,
    )

    from rehearsal.serving.sglang.diffusion import flow

    template = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0)
    (scheduler,) = flow.stream_schedulers(
        template, 1, shift=shift, sigmas=flow.uniform_sigmas(steps)
    )
    assert float(scheduler.sigmas[-1]) == 0.0
    assert_goldens(
        f"flow/{steps}/{shift}",
        {"sigmas": scheduler.sigmas[:-1], "timesteps": scheduler.timesteps},
    )
    # SGLang adds in float32, Saros in bf16: equal on CUDA, where serving
    # runs; CPU bf16 arithmetic rounds differently.
    sample, velocity = step_inputs(steps, shift)
    stepped = scheduler.step(
        velocity, scheduler.timesteps[0], sample, return_dict=False
    )
    expected = _goldens()[1][f"flow_step/{steps}/{shift}"]
    torch.testing.assert_close(stepped[0], expected, rtol=1e-2, atol=1e-2)
    assert template.shift == 1.0
