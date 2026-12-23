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

"""CPU numerical regressions against saved training-code outputs.

The state stream and memory use the real GigaWorld operators. Both tiny
transformers retain their model wiring and weights. PyTorch reference
operations stand in for fused GPU kernels on CPU.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch
from _fakes.sglang_standalone import (
    init_single_process,
    module_state,
    restore_module_state,
    use_reference_ops,
)
from safetensors.torch import load_file

from rehearsal.world_models.gigaworld.architecture import StateStreamConfig
from rehearsal.world_models.gigaworld.components.state import (
    StateEmbedder,
    StateHead,
    StateInputs,
)
from rehearsal.world_models.gigaworld.memory import (
    MemoryLayout,
    append_history,
    assemble_memory,
    empty_memory,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def random_weights(model: torch.nn.Module, seed: int):
    generator = torch.Generator().manual_seed(seed)
    return {
        name: 0.1 * torch.randn(value.shape, generator=generator)
        for name, value in sorted(model.state_dict().items())
    }


STATE = StateStreamConfig(max_state_dim=24, max_embodiments=4, time_fourier_dim=8)


@pytest.fixture(scope="module")
def goldens():
    return load_file(str(FIXTURES / "gigaworld/goldens.safetensors"))


def test_memory_equals_the_training_codes(goldens):
    layout = MemoryLayout(4, 2, 1)
    appended = append_history(
        goldens["memory/in/memory"], goldens["memory/in/latents"], layout
    )
    terms = assemble_memory(appended, layout)
    outputs = {
        "appended": appended,
        "long": terms.long,
        "mid": terms.mid,
        "short": terms.short,
        "long_positions": terms.long_positions,
        "mid_positions": terms.mid_positions,
        "short_positions": terms.short_positions,
        "empty": empty_memory(2, 4, (4, 12), layout, dtype=torch.float32),
        "window_positions": layout.window_positions(2),
    }
    for name, value in outputs.items():
        expected = goldens[f"memory/out/{name}"]
        assert value.dtype == expected.dtype and torch.equal(value, expected), name


def state_inputs(goldens) -> StateInputs:
    return StateInputs(
        **{
            name: goldens[f"state/in/{name}"]
            for name in (
                "values",
                "field_mask",
                "timestamps",
                "positions",
                "timesteps",
                "embodiment_ids",
            )
        }
    )


def test_state_embedder_and_head_equal_the_training_codes(goldens):
    embedder, head = StateEmbedder(STATE, 32), StateHead(STATE, 32)
    embedder.load_state_dict(random_weights(embedder, seed=3))
    head.load_state_dict(random_weights(head, seed=3))
    state = state_inputs(goldens)
    assert state.validate(2, STATE) == 7
    with torch.no_grad():
        embedding = embedder(state)
        velocity = head(goldens["state/in/hidden"], goldens["state/in/temb"])
    torch.testing.assert_close(
        embedding, goldens["state/out/embedding"], rtol=1e-5, atol=1e-6
    )
    torch.testing.assert_close(
        velocity, goldens["state/out/velocity"], rtol=1e-5, atol=1e-6
    )


def reference_varlen_attention(q, k, v, layout):
    """Per-branch attention of the packed varlen layout (FlashAttention's semantics)."""
    outputs = []
    repeat = q.shape[1] // k.shape[1]
    for index in range(layout.batch):
        rows_q = slice(int(layout.cu_q[index]), int(layout.cu_q[index + 1]))
        rows_k = slice(int(layout.cu_k[index]), int(layout.cu_k[index + 1]))
        qs = q[rows_q].transpose(0, 1)
        ks = k[rows_k].repeat_interleave(repeat, dim=1).transpose(0, 1)
        vs = v[rows_k].repeat_interleave(repeat, dim=1).transpose(0, 1)
        out = torch.nn.functional.scaled_dot_product_attention(qs, ks, vs)
        outputs.append(out.transpose(0, 1))
    return torch.cat(outputs)


@pytest.fixture
def sglang_cpu(monkeypatch):
    monkeypatch.setenv("SGLANG_DIFFUSION_PLATFORM_OVERRIDE", "cpu")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    pytest.importorskip("sglang.multimodal_gen")
    state = module_state()
    try:
        init_single_process()
        yield
    finally:
        restore_module_state(state)


def tiny_dit(dit, case):
    from sglang.multimodal_gen.configs.models.dits.cosmos3video import (
        Cosmos3VideoConfig,
    )

    hf_config = copy.deepcopy(case["hf_config"])
    arch = Cosmos3VideoConfig()
    arch.update_model_arch(copy.deepcopy(hf_config))
    model = dit.CosmosWMTransformer(arch, hf_config).float().eval()
    generator = torch.Generator().manual_seed(case["weights_seed"])
    weights = {
        name: 0.2 * torch.randn(value.shape, generator=generator)
        for name, value in sorted(model.state_dict().items())
    }
    model.load_state_dict(weights, strict=True)
    return use_reference_ops(model)


def test_cosmos_forward_matches_the_training_code(monkeypatch, sglang_cpu):
    from rehearsal.world_models.cosmos.serving import dit
    from rehearsal.world_models.cosmos.serving import layout as lay

    case = json.loads((FIXTURES / "cosmos/goldens.json").read_text())["dit"]
    tensors = load_file(str(FIXTURES / "cosmos/goldens.safetensors"))

    monkeypatch.setattr(dit, "_varlen_attention", reference_varlen_attention)
    model = tiny_dit(dit, case)
    branch = lay.BranchLayout(
        case["views"],
        case["latent_frames"],
        *lay.patch_grid(tuple(case["latent_size"])),
        case["chunk"],
        case["chunk"] + 1,
    )
    with torch.no_grad():
        text = model.encode_text(case["token_ids"])
        assert list(text.lengths) == case["text_lengths"]
        positions = torch.stack(
            [
                lay.gen_positions(
                    branch,
                    length,
                    fps=case["fps"],
                    base_fps=24.0,
                    temporal_compression=4,
                    margin=15000,
                )
                for length in text.lengths
            ],
            dim=1,
        )
        rope = model.rope_cache(positions, model.proj_in.weight.dtype)
        video, action = model.forward_branches(
            tensors["dit.latents"],
            tensors["dit.payload"],
            tensors["dit.timestep"],
            text=text,
            rope=rope,
            layout=lay.packed_layout(
                text.lengths, branch.gen_tokens, torch.device("cpu")
            ),
            vision_noisy=lay.vision_noisy_frames(branch),
            payload_noisy=lay.payload_noisy_rows(branch),
            domain_ids=tensors["dit.domain_ids"],
        )
    tolerance = {"rtol": 1e-5, "atol": 1e-6}
    torch.testing.assert_close(text.kv[0][0], tensors["dit.text_k0"], **tolerance)
    torch.testing.assert_close(text.kv[1][1], tensors["dit.text_v1"], **tolerance)
    torch.testing.assert_close(rope[0], tensors["dit.rope"], **tolerance)
    torch.testing.assert_close(video, tensors["dit.video"], **tolerance)
    torch.testing.assert_close(action, tensors["dit.action"], **tolerance)


@pytest.fixture
def giga_dit(sglang_cpu):
    from types import SimpleNamespace

    from rehearsal.world_models.gigaworld.config import ModelConfig, TemporalConfig
    from rehearsal.world_models.gigaworld.serving import dit, manifest

    # Only model and temporal dimensions enter this transformer. The training
    # fixture uses a different version of the standalone renderer and URDF schema.
    payload = json.loads((FIXTURES / "gigaworld/tiny_config.json").read_text())
    config = SimpleNamespace(
        model=ModelConfig.from_dict(payload["model"]),
        temporal=TemporalConfig.from_dict(payload["temporal"]),
    )
    hf_config = manifest.transformer_config(config)
    arch = dit.GigaWorldHeliosConfig()
    arch.update_model_arch(hf_config)
    model = dit.GigaWorldHeliosTransformer(arch, hf_config).float().eval()
    model.load_state_dict(random_weights(model, 0), strict=True)
    return use_reference_ops(model)


def gigaworld_inputs(goldens):
    """The golden DiT inputs: window, text, memory terms and state tokens."""
    values = {
        name[len("dit/in/") :]: value
        for name, value in goldens.items()
        if name.startswith("dit/in/")
    }
    state = StateInputs(
        **{
            name: values[f"state_{name}"]
            for name in (
                "values",
                "field_mask",
                "timestamps",
                "positions",
                "timesteps",
                "embodiment_ids",
            )
        }
    )
    terms = assemble_memory(values["memory"], MemoryLayout(4, 2, 1))
    return values, terms, state


def test_gigaworld_dit_predictions_match_training(giga_dit, goldens):
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        set_forward_context,
    )

    model = giga_dit
    values, terms, state = gigaworld_inputs(goldens)
    video, text = values["video"], values["text"]
    with (
        torch.no_grad(),
        set_forward_context(current_timestep=0, attn_metadata=None, forward_batch=None),
    ):
        full_video, full_state = model(
            video, values["timesteps"], text, values["positions"], terms, state
        )
        memory_only = model(
            video, values["timesteps"], text, values["positions"], terms
        )
        no_memory_video, no_memory_state = model(
            video,
            values["scalar_timesteps"],
            text,
            values["batched_positions"],
            None,
            state,
        )
    outputs = {
        "full_video": full_video,
        "full_state": full_state,
        "memory_only": memory_only,
        "no_memory_video": no_memory_video,
        "no_memory_state": no_memory_state,
    }
    for name, value in outputs.items():
        torch.testing.assert_close(
            value, goldens[f"dit/out/{name}"], rtol=1e-5, atol=1e-6, msg=name
        )
    assert not full_state[~state.field_mask].any()
    assert not torch.allclose(full_video, memory_only)  # video attends to the states


def test_gigaworld_checkpoint_names_map_one_to_one(giga_dit):
    from sglang.multimodal_gen.runtime.loader.utils import get_param_names_mapping

    model = giga_dit
    names = json.loads((FIXTURES / "gigaworld/goldens.json").read_text())[
        "checkpoint_names"
    ]
    mapping = get_param_names_mapping(
        model.param_names_mapping, valid_target_names=set(model.state_dict())
    )
    targets = [mapping(name)[0] for name in names]
    assert len(set(targets)) == len(targets)
    assert set(targets) == set(model.state_dict())
