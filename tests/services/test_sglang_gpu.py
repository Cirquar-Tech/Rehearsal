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

"""Run both managed runtimes on one explicitly selected GPU with tiny local weights."""

import json
import os
from contextlib import closing

import pytest
import torch
from _fakes.rollout import rollout_cfg

from rehearsal.core.reward import SRTSpec
from rehearsal.serving.sglang.diffusion.engine import SGLangEngine
from rehearsal.serving.sglang.diffusion.launch import DiffusionSpec
from rehearsal.serving.sglang.launcher import launch

pytestmark = pytest.mark.gpu


@pytest.fixture
def gpu():
    device = os.environ.get("REHEARSAL_TEST_SGLANG_GPU")
    if not device or device != os.environ.get("CUDA_VISIBLE_DEVICES") or "," in device:
        pytest.skip(
            "set REHEARSAL_TEST_SGLANG_GPU and CUDA_VISIBLE_DEVICES to the same idle GPU"
        )
    return device


def test_tiny_srt_sleep_resume_on_gpu(tmp_path, gpu):
    """Use a locally generated transformer and tokenizer to exercise SRT."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    from rehearsal.rewards.config import normalize_reward_model_cfg
    from rehearsal.rewards.sglang.http import SglangServerClient
    from rehearsal.services.reward_server import SRTLaunchSpec

    checkpoint = tmp_path / "llama"
    config = LlamaConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=1024,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        LlamaForCausalLM(config).to(torch.bfloat16).save_pretrained(checkpoint)
    vocab = {f"t{i}": i for i in range(256)}
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="t0"))
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="t0", bos_token="t1", eos_token="t2"
    ).save_pretrained(checkpoint)

    cfg = rollout_cfg(tmp_path, srt=True).embodiments.realworld
    section = cfg.reward_model
    section.model.path = str(checkpoint)
    section.max_length = 512
    section.inference_micro_batch_size = 2
    section.server.options.release_weights = True
    section.server.options.timeout_seconds = 300
    section.server.options.engine_args = {
        "dtype": "bfloat16",
        "attention_backend": "triton",
        "sampling_backend": "pytorch",
    }
    normalize_reward_model_cfg(cfg)
    spec = SRTLaunchSpec(section, SRTSpec(0), "127.0.0.1", gpu, tmp_path / "srt.log")
    with (
        closing(launch(spec)) as handle,
        closing(
            SglangServerClient(
                [handle.endpoint], render=None, timeout=30, max_concurrency=1
            )
        ) as scorer,
    ):
        results = []
        for _ in range(2):
            assert handle.sleeping
            handle.wake()
            assert handle.health()
            (reply,) = scorer._batch(
                [
                    {
                        "input_ids": [1, 3, 4],
                        "sampling_params": {"temperature": 0, "max_new_tokens": 1},
                    }
                ]
            )
            results.append(reply["output_ids"])
            handle.sleep()
        assert len(results[0]) == 1 and results[0] == results[1]
    assert not handle.health()


def test_tiny_diffusion_sleep_resume_on_gpu(tmp_path, gpu, monkeypatch):
    """Test the native scheduler with a single CUDA linear layer."""
    from safetensors.torch import save_file

    class ProbeEngine(SGLangEngine):
        _plugin_module = "_fakes.diffusion_probe"
        _pipeline_name = "RehearsalCudaProbePipeline"

        def rollout(self, value):
            return self._serve(value)

        def _build_requests(self, value):
            from _fakes.diffusion_probe import request

            return [request(self.server_args, self._next_request_id(), value)]

        def _parse_outputs(self, results, value):
            (reply,) = results
            if self._output_error(reply):
                raise RuntimeError(str(reply))
            return reply.output[0]

    monkeypatch.setenv("SGLANG_EXTERNAL_MODEL_PACKAGE", ProbeEngine._plugin_module)
    root = tmp_path
    layer = root / "transformer"
    layer.mkdir()
    (root / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": ProbeEngine._pipeline_name,
                "_diffusers_version": "0.37.0",
                "transformer": ["diffusers", "TinyTransformer"],
            }
        )
    )
    (layer / "config.json").write_text('{"_class_name":"TinyTransformer"}')
    save_file(
        {"weight": 2 * torch.eye(16)},
        str(layer / "diffusion_pytorch_model.safetensors"),
    )

    def factory(*, server_args):
        return ProbeEngine(root, server_args=server_args, reply_timeout_s=60)

    handle = launch(DiffusionSpec(factory=factory, release_memory=True))
    try:
        assert handle.sleeping and handle.health()
        for value in (3, 7):
            handle.wake()
            assert not handle.sleeping and handle.health()
            result = handle.endpoint.rollout(value)
            assert result["pid"] != os.getpid()
            assert result["device"].startswith("cuda")
            assert result["sum"] == 32 * value
            handle.sleep()
            assert handle.sleeping and handle.health()
    finally:
        handle.close()
    assert not handle.health()
