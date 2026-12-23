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

import json
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import GemmaConfig

from rehearsal.policies.modules.attention import (
    DEFAULT_SDPA_BACKENDS,
    use_default_sdpa_kernels,
)
from rehearsal.policies.openpi.transformers5_compat import (
    GemmaModel,
    GemmaRotaryEmbedding,
    PaliGemmaWithExpertModel,
    _apply_rotary_pos_emb,
    _merge_attention_heads,
    _sdpa_attention_forward,
)


def test_merge_attention_heads_flattens_for_output_projection():
    attention_output = torch.zeros(2, 7, 8, 256)

    merged = _merge_attention_heads(attention_output)

    assert merged.shape == (2, 7, 2048)


def _config(width=32):
    config = GemmaConfig(
        hidden_size=width,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=16,
        attention_dropout=0.0,
    )
    config._attn_implementation = "eager"
    return config


def _reference_attention(q, k, v, visible, scale):
    """Grouped-query attention in float64; a query that sees nothing (a
    padding row) attends uniformly."""
    groups = q.shape[1] // k.shape[1]
    k = k.double().repeat_interleave(groups, dim=1)
    v = v.double().repeat_interleave(groups, dim=1)
    logits = q.double() @ k.transpose(-1, -2) * scale
    if visible is not None:
        logits = logits.masked_fill(~visible, float("-inf"))
        blind = ~visible.any(dim=-1, keepdim=True)
        logits = torch.where(blind, torch.zeros_like(logits), logits)
    return (logits.softmax(dim=-1) @ v).transpose(1, 2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("kv_heads", [1, 2, 4])
@pytest.mark.parametrize("mask_kind", ["none", "bool", "additive"])
def test_sdpa_attention_matches_exact_attention(dtype, kv_heads, mask_kind):
    torch.manual_seed(3)
    q = torch.randn(2, 4, 9, 32).to(dtype)
    k = torch.randn(2, kv_heads, 13, 32).to(dtype)
    v = torch.randn_like(k)
    visible = torch.ones(2, 1, 9, 13, dtype=torch.bool)
    if mask_kind != "none":
        visible[:, :, :, 8:] = False
        visible[0, :, -1] = False  # A padding query that sees nothing.
    mask = None if mask_kind == "none" else visible
    if mask_kind == "additive":
        mask = torch.where(visible, 0.0, -2.3819763e38)
    module = SimpleNamespace(scaling=32**-0.5, attention_dropout=0.0, training=False)
    sdpa = _sdpa_attention_forward(module, q, k, v, mask)
    expected = _reference_attention(
        q, k, v, None if mask_kind == "none" else visible, 32**-0.5
    )
    assert sdpa.shape == (2, 9, 4, 32) and sdpa.dtype == dtype
    assert torch.isfinite(sdpa).all()
    tolerance = 1e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(sdpa.double(), expected, atol=tolerance, rtol=tolerance)


def _sdpa_state() -> tuple[set[int], list[int]]:
    from torch.nn.attention import _cur_sdpa_kernel_backends

    return {int(b) for b in _cur_sdpa_kernel_backends()}, list(
        torch._C._get_sdp_priority_order()
    )


def test_default_sdpa_kernels_match_a_fresh_process_and_persist():
    """Importing SGLang disables cuDNN attention and moves it first in the
    priority order. The setting persists through backward recomputation."""
    fresh = json.loads(
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import json, torch; from torch.nn.attention import "
                "_cur_sdpa_kernel_backends as c; print(json.dumps([sorted(int(b) "
                "for b in c()), torch._C._get_sdp_priority_order()]))",
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    original = _sdpa_state()
    try:
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch._C._set_sdp_priority_order([3, 1, 2, 0, 4])
        use_default_sdpa_kernels()
        after = _sdpa_state()
        assert [sorted(after[0]), after[1]] == fresh
    finally:
        from torch.nn.attention import SDPBackend, _sdpa_kernel

        _sdpa_kernel([SDPBackend(b) for b in original[0]])
        torch._C._set_sdp_priority_order(original[1])


_FIRST_CALL = """
import json, torch
from torch import nn
from rehearsal.policies.modules.attention import use_default_sdpa_kernels

device = torch.device("cuda", 0)
generator = torch.Generator(device).manual_seed(0)
# SigLIP's attention in the pi0.5 vision tower: 16 heads of 72 over 256 patches.
q, k, v = (
    torch.randn(16, 16, 256, 72, device=device, dtype=torch.bfloat16, generator=generator)
    for _ in range(3)
)
outputs, orders = [], []
for _ in range(2):  # as the policy: reset before every forward
    use_default_sdpa_kernels(device)
    outputs.append(nn.functional.scaled_dot_product_attention(q, k, v))
    orders.append(list(torch._C._get_sdp_priority_order()))
print(json.dumps({
    "maxdiff": float((outputs[0].float() - outputs[1].float()).abs().max()),
    "orders": orders,
}))
"""


@pytest.mark.gpu
def test_default_sdpa_kernels_hold_from_the_first_cuda_attention():
    """On Hopper, PyTorch puts cuDNN first on the first CUDA attention call.
    The policy must use the default order from its first forward pass."""
    if not torch.cuda.is_available():
        pytest.skip("The reordering happens at the first CUDA attention.")
    report = json.loads(
        subprocess.run(
            [sys.executable, "-c", _FIRST_CALL],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    default = [int(backend) for backend in DEFAULT_SDPA_BACKENDS]
    assert report["orders"] == [default, default]
    assert report["maxdiff"] == 0.0


def _rotary(dtype=torch.float32, head_dim=256):
    config = _config()
    config.head_dim = head_dim
    return GemmaRotaryEmbedding(config).to(dtype=dtype)


def _rotate(x, positions, rotary):
    """``x`` is ``[B, L, H, D]``."""
    cos, sin = rotary(x, positions)
    q, k = _apply_rotary_pos_emb(x.transpose(1, 2), x.transpose(1, 2), cos, sin)
    torch.testing.assert_close(q, k, atol=0, rtol=0)
    return q.transpose(1, 2)


def test_rope_matches_the_closed_form():
    """OpenPI's Gemma RoPE: frequency ``10000^(-2i/D)``, and the halves
    ``(x1, x2)`` of each head rotated by ``position * frequency``."""
    torch.manual_seed(11)
    x = torch.randn(2, 5, 4, 256)
    positions = torch.tensor([[-1, 0, 1, 37, 255]]).expand(2, -1)
    frequency = 10000.0 ** (-torch.arange(128, dtype=torch.float64) / 128)
    angle = positions[..., None, None].double() * frequency
    x1, x2 = x.double().chunk(2, dim=-1)
    expected = torch.cat(
        [x1 * angle.cos() - x2 * angle.sin(), x2 * angle.cos() + x1 * angle.sin()], -1
    )
    torch.testing.assert_close(
        _rotate(x, positions, _rotary()).double(), expected, atol=1e-4, rtol=1e-4
    )
    # Position 0 leaves the vector as it is.
    torch.testing.assert_close(_rotate(x, positions, _rotary())[:, 1], x[:, 1])


def test_rope_scores_depend_only_on_relative_position():
    torch.manual_seed(12)
    rotary = _rotary(head_dim=64)
    q, k = torch.randn(1, 1, 1, 64), torch.randn(1, 1, 1, 64)

    def score(m, n):
        rq = _rotate(q, torch.tensor([[m]]), rotary)
        rk = _rotate(k, torch.tensor([[n]]), rotary)
        return float((rq * rk).sum())

    for shift in (1, 17, 900):
        assert abs(score(5, 2) - score(5 + shift, 2 + shift)) < 1e-3


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rope_computes_in_fp32_after_backbone_dtype_cast(dtype):
    """The angles stay FP32 under the backbone's ``.to(bfloat16)``, and a bf16
    input is rounded once, after the rotation."""
    torch.manual_seed(13)
    rotary = _rotary(dtype)
    x = torch.randn(2, 7, 4, 256).to(dtype)
    positions = torch.tensor([[-1, 0, 1, 767, 968, 1017, 8191]]).expand(2, -1)
    cos, sin = rotary(x, positions)
    assert cos.dtype == sin.dtype == torch.float32
    rotated = _rotate(x, positions, rotary)
    assert rotated.dtype == dtype
    exact = _rotate(x.float(), positions, _rotary())
    torch.testing.assert_close(rotated, exact.to(dtype), atol=0, rtol=0)
    assert rotary.state_dict() == {}  # No new persistent checkpoint keys.


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_joint_forward_matches_read_only_prefix_cache_and_backprop(dtype):
    """Real tiny Gemma layers, joint and with the prefix cache."""
    torch.manual_seed(7)
    vlm_config, expert_config = _config(32), _config(24)
    model = PaliGemmaWithExpertModel.__new__(PaliGemmaWithExpertModel)
    nn.Module.__init__(model)
    model.paligemma = nn.Module()
    model.paligemma.config = SimpleNamespace(text_config=vlm_config)
    model.paligemma.language_model = GemmaModel(vlm_config).to(dtype)
    model.gemma_expert = nn.Module()
    model.gemma_expert.model = GemmaModel(expert_config).to(dtype)
    for parameter in model.paligemma.parameters():
        parameter.requires_grad_(False)
    prefix, suffix = torch.randn(2, 5, 32).to(dtype), torch.randn(2, 3, 24).to(dtype)
    valid = torch.ones(2, 8, dtype=torch.bool)
    valid[0, 3:5] = False
    positions = valid.int().cumsum(1) - 1
    visible = valid[:, None, :, None] & valid[:, None, None, :]
    visible[:, :, :5, 5:] = False
    mask = torch.where(visible, 0.0, -2.3819763e38)
    joint, _ = model(
        inputs_embeds=[prefix, suffix], attention_mask=mask, position_ids=positions
    )
    pref, cache = model(
        inputs_embeds=[prefix, None],
        attention_mask=mask[:, :, :5, :5],
        position_ids=positions[:, :5],
        use_cache=True,
    )
    before = [(layer.keys.clone(), layer.values.clone()) for layer in cache.layers]
    for _ in range(2):
        cached, _ = model(
            inputs_embeds=[None, suffix],
            attention_mask=mask[:, :, 5:],
            position_ids=positions[:, 5:],
            past_key_values=cache,
            use_cache=False,
        )
        # All-masked prefix query rows have different key counts in full vs
        # cached passes; only valid prefix outputs are semantically comparable.
        torch.testing.assert_close(joint[0][valid[:, :5]], pref[0][valid[:, :5]])
        torch.testing.assert_close(joint[1], cached[1])
        for layer, (keys, values) in zip(cache.layers, before, strict=True):
            torch.testing.assert_close(layer.keys, keys, atol=0, rtol=0)
            torch.testing.assert_close(layer.values, values, atol=0, rtol=0)
    joint[1].float().square().mean().backward()
    gradients = [p.grad for p in model.gemma_expert.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    assert any(g.abs().sum() > 0 for g in gradients)
    assert all(p.grad is None for p in model.paligemma.parameters())


def test_generated_causal_mask_matches_an_explicit_causal_mask():
    """Without a 4D mask the model builds one through the pinned Transformers API."""
    torch.manual_seed(3)
    model = GemmaModel(_config(32)).eval()
    embeds = torch.randn(2, 6, 32)
    allowed = torch.ones(6, 6, dtype=torch.bool).tril()
    explicit = torch.where(allowed, 0.0, torch.finfo(torch.float32).min)[None, None]
    with torch.no_grad():
        generated = model(inputs_embeds=embeds, use_cache=False).last_hidden_state
        reference = model(
            inputs_embeds=embeds,
            attention_mask=explicit.expand(2, 1, 6, 6),
            use_cache=False,
        ).last_hidden_state
    torch.testing.assert_close(generated, reference)
