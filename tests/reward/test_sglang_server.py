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

"""SGLang reward servers: their command, the HTTP client and the config, on CPU."""

from __future__ import annotations

import base64
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest
import torch
from _fakes.recipe import reward_defaults, server_options
from _fakes.reward_protocols import protocol_path
from _fakes.sglang_server import FakeSglangServer
from omegaconf import OmegaConf
from PIL import Image

from rehearsal.rewards import reward_spec
from rehearsal.rewards.config import normalize_reward_model_cfg
from rehearsal.rewards.protocol import PromptSpec
from rehearsal.rewards.sglang import serve
from rehearsal.rewards.sglang.config import sglang_options
from rehearsal.rewards.sglang.executor import SglangRewardExecutor
from rehearsal.rewards.sglang.http import (
    SglangRewardError,
    SglangServerClient,
    check_server_prompt,
    image_data_url,
)
from rehearsal.rewards.sglang.serve import (
    server_arguments,
    server_command,
    server_environment,
)


@pytest.fixture
def server():
    fake = FakeSglangServer()
    yield fake
    fake.close()


def render(messages):
    return "|".join(
        part["text"]
        for message in messages
        if not isinstance(message["content"], str)
        for part in message["content"]
        if part["type"] == "text"
    )


def client(server, **overrides):
    settings = {"render": render, "timeout": 10, "max_concurrency": 4, **overrides}
    return SglangServerClient([server.url], **settings)


def chat(text="judge", images=1):
    image = Image.fromarray(np.arange(48, dtype=np.uint8).reshape(4, 4, 3))
    content = [{"type": "text", "text": text}]
    content += [{"type": "image", "image": image}] * images
    return [{"role": "system", "content": "s"}, {"role": "user", "content": content}]


def option_value(arguments, flag):
    return arguments[arguments.index(flag) + 1]


def section(kind="sparse", **options):
    protocol = (
        protocol_path("realworld", "sparse")
        if kind == "sparse"
        else protocol_path("robocasa", "rubric")
    )
    return OmegaConf.create(
        {
            "type": kind,
            "protocol": protocol,
            "model": {"path": "/your/path/checkpoint"},
            "server": {
                "gpus_per_server": 1,
                "options": server_options(kind, **options),
            },
            "inference_micro_batch_size": 4,
            "max_length": 2048,
        }
    )


def _arguments(cfg, *, host, port):
    shape = reward_spec(SimpleNamespace(reward_model=cfg)).srt
    return server_arguments(cfg, host=host, port=port, shape=shape)


def test_server_arguments_follow_the_section_and_protocol():
    arguments = _arguments(
        section(engine_args={"linear_attn_backend": "triton"}),
        host="127.0.0.1",
        port=8123,
    )
    assert option_value(arguments, "--model-path") == "/your/path/checkpoint"
    assert option_value(arguments, "--tokenizer-path") == "/your/path/checkpoint"
    assert json.loads(option_value(arguments, "--limit-mm-data-per-request")) == {
        "image": 3
    }
    assert json.loads(option_value(arguments, "--mm-process-config")) == {"image": {}}
    assert option_value(arguments, "--max-running-requests") == "4"
    assert option_value(arguments, "--context-length") == "2048"
    assert option_value(arguments, "--max-total-tokens") == "8192"
    assert option_value(arguments, "--mem-fraction-static") == "0.95"
    assert option_value(arguments, "--sampling-defaults") == "openai"
    assert option_value(arguments, "--linear-attn-backend") == "triton"
    assert option_value(arguments, "--port") == "8123"
    for switch in ("--enable-memory-saver", "--disable-radix-cache"):
        assert switch in arguments
    # Weights stay on the GPU by default, so they need no CPU copy.
    assert "--enable-weights-cpu-backup" not in arguments
    # Sparse scoring runs without CUDA graphs.
    assert option_value(arguments, "--cuda-graph-backend-decode") == "disabled"
    assert option_value(arguments, "--cuda-graph-backend-prefill") == "disabled"


def test_rubric_servers_take_prefitted_images_and_decode_with_cuda_graphs():
    arguments = _arguments(section("rubric"), host="h", port=1)
    assert json.loads(option_value(arguments, "--mm-process-config")) == {
        "image": {"do_resize": False}
    }
    assert json.loads(option_value(arguments, "--limit-mm-data-per-request")) == {
        "image": 40
    }
    assert option_value(arguments, "--cuda-graph-max-bs-decode") == "4"
    assert "--cuda-graph-backend-decode" not in arguments
    # Breakable prefill graphs are incompatible with the memory saver.
    assert option_value(arguments, "--cuda-graph-backend-prefill") == "disabled"
    # Generation keeps the bf16 lm_head; only sparse scoring reads logits.
    assert "--enable-fp32-lm-head" not in arguments


def test_sparse_servers_compute_the_answer_logits_in_fp32():
    arguments = _arguments(section("sparse"), host="h", port=1)
    assert "--enable-fp32-lm-head" in arguments
    with pytest.raises(ValueError, match="cannot set"):
        sglang_options(
            server_options("sparse", engine_args={"enable_fp32_lm_head": True})
        )


def test_the_server_runs_in_this_interpreter_isolated_from_pythonpath():
    cfg = section()
    command = server_command(
        cfg, host="h", port=1, shape=reward_spec(SimpleNamespace(reward_model=cfg)).srt
    )
    assert command[:3] == [sys.executable, "-I", str(serve.SERVER)]


def test_the_server_environment_passes_the_runtime_through(monkeypatch):
    monkeypatch.setenv("LD_LIBRARY_PATH", "/your/path/cuda13/lib")
    monkeypatch.setenv("CUDA_HOME", "/your/path/cuda13")
    monkeypatch.setenv("PATH", "/your/path/cuda13/bin")
    for name in ("RANK", "RAY_ADDRESS", "MASTER_ADDR", "TORCHELASTIC_RUN_ID"):
        monkeypatch.setenv(name, "parent")
    monkeypatch.setenv("SGLANG_EXTERNAL_MODEL_PACKAGE", "private_wm.plugin")
    environment = server_environment("3", parent=77)
    assert "SGLANG_EXTERNAL_MODEL_PACKAGE" not in environment
    assert environment["LD_LIBRARY_PATH"] == "/your/path/cuda13/lib"
    assert environment["CUDA_HOME"] == "/your/path/cuda13"
    assert environment["PATH"] == "/your/path/cuda13/bin"
    assert environment["CUDA_VISIBLE_DEVICES"] == "3"
    assert environment["REHEARSAL_SGLANG_PARENT_PID"] == "77"
    assert environment["SGLANG_MEMORY_SAVER_CUDA_GRAPH"] == "true"
    for name in ("RANK", "RAY_ADDRESS", "MASTER_ADDR", "TORCHELASTIC_RUN_ID"):
        assert name not in environment
    # Idle pooled connections stay open (SGLang closes them after 5 s).
    assert environment["SGLANG_TIMEOUT_KEEP_ALIVE"] == "86400"
    monkeypatch.setenv("SGLANG_TIMEOUT_KEEP_ALIVE", "600")
    assert server_environment("3")["SGLANG_TIMEOUT_KEEP_ALIVE"] == "600"


@pytest.mark.parametrize(
    "options",
    [
        {"mem_fraction_static": 0.85},  # Memory is not an option.
        {"max_total_tokens": 8192},
        {"chunked_prefill_size": -1},
        {"cuda_graph": "true"},
        {"timeout_seconds": float("nan")},
        {"engine_args": {"context_length": 4096}},
        {"engine_args": {"tp-size": 2}},
        {"engine_args": {"pp-size": 2}},
        {"engine_args": {"pp_size": 1, "pp-size": 2}},
        {"engine_args": {"tensor_parallel_size": 2}},
        {"engine_args": {"pipeline_parallel_size": 2}},
        {"engine_args": {"pp_size": True}},
        {"engine_args": {"dp_size": 2}},
        {"engine_args": {"enable_mixed_chunk": False}},
        {"gpu_memory_utilization": 0.6},
    ],
)
def test_invalid_server_options_are_rejected(options):
    with pytest.raises(ValueError, match=r"reward_model\.server\.options"):
        sglang_options(server_options("sparse", **options))


def test_images_travel_losslessly_as_png_data_urls():
    image = Image.fromarray(np.arange(48, dtype=np.uint8).reshape(4, 4, 3))
    header, data = image_data_url(image).split(",", 1)
    assert header == "data:image/png;base64"
    decoded = np.asarray(Image.open(io.BytesIO(base64.b64decode(data))))
    assert decoded.tolist() == np.arange(48).reshape(4, 4, 3).tolist()


def test_logprobs_of_the_requested_tokens_in_request_order(server):
    reward = client(server)
    scores = reward.next_token_logprobs([chat(images=1), chat(images=2)], [12, 11])
    assert torch.allclose(scores, torch.tensor([[2.2, 2.1], [3.2, 3.1]]))
    # The client sends both requests concurrently; they may arrive in any order.
    assert [path for path, _ in server.requests] == ["/generate", "/generate"]
    bodies = sorted(
        (body for _, body in server.requests), key=lambda b: len(b["image_data"])
    )
    assert [len(body["image_data"]) for body in bodies] == [1, 2]
    body = bodies[0]
    assert body["text"] == "judge"
    assert body["image_data"][0].startswith("data:image/png;base64,")
    assert body["return_logprob"] is True and body["token_ids_logprob"] == [12, 11]
    sampling = body["sampling_params"]
    assert sampling["max_new_tokens"] == 1 and sampling["temperature"] == 0.0
    assert sampling["top_p"] == 1.0 and sampling["repetition_penalty"] == 1.0


def test_timing_splits_request_preparation_from_server_time_and_resets(server):
    reward = client(server)
    assert reward.consume_timing() == {
        "encode_time": 0.0,
        "server_time": 0.0,
        "requests": 0.0,
    }
    reward.next_token_logprobs([chat(images=2), chat(images=1)], [12, 11])
    timing = reward.consume_timing()
    assert timing["requests"] == 2
    assert timing["encode_time"] > 0 and timing["server_time"] > 0
    assert timing["decode_time"] > 0
    assert timing["http/requests"] == timing["http/branches"] == 2
    assert timing["http/sent_bytes"] > timing["http/received_bytes"] > 0
    assert timing["http/request_time"] >= timing["http/http_time"] > 0
    assert timing["http/queue_wait_time"] >= 0
    reset = reward.consume_timing()
    assert reset["requests"] == 0 and "http/requests" not in reset


def test_srt_caller_owns_one_http_loop_and_closes_it_on_shutdown(server):
    reward = client(server)
    loop = reward._loop
    try:
        with ThreadPoolExecutor(2) as callers:
            results = list(
                callers.map(lambda _: reward.generate([chat()], [99], 3), range(4))
            )
        assert all(rows[0]["token_ids"] == server.generation for rows in results)
        assert reward.consume_timing()["http/requests"] == 4
        assert loop is reward._loop and loop.is_running()
    finally:
        reward.close()
        reward.close()
    assert loop.is_closed()
    with pytest.raises(SglangRewardError, match="closed"):
        reward.generate([chat()], [99], 3)
    assert server.paths() == ["/generate"] * 4


def test_srt_empty_reply_raises_without_replay(server):
    reward = client(server)
    try:
        server.generate = lambda body: None
        with pytest.raises(SglangRewardError, match="invalid JSON"):
            reward.generate([chat()], [99], 3)
        assert server.paths() == ["/generate"]
    finally:
        reward.close()


def test_generation_returns_token_ids_and_finish_reason(server):
    reward = client(server)
    assert reward.generate([chat()], [7], max_new_tokens=9) == [
        {"token_ids": [5, 6, 7], "finish_reason": "stop"}
    ]
    sampling = server.requests[0][1]["sampling_params"]
    assert sampling["stop_token_ids"] == [7] and sampling["max_new_tokens"] == 9
    assert sampling["temperature"] == 0.0 and sampling["ignore_eos"] is False
    server.finish_reason = "abort"
    with pytest.raises(SglangRewardError, match="did not finish normally"):
        reward.generate([chat()], [7], max_new_tokens=9)
    with pytest.raises(SglangRewardError, match="did not finish normally"):
        reward.next_token_logprobs([chat()], [1, 2])


def test_failures_raise_instead_of_imputing(server):
    server.status = 500
    with pytest.raises(SglangRewardError, match="answered 500"):
        client(server).next_token_logprobs([chat()], [1, 2])
    unreachable = SglangServerClient(
        ["http://127.0.0.1:9"], render=render, timeout=2, max_concurrency=1
    )
    with pytest.raises(SglangRewardError, match="request failed"):
        unreachable.generate([chat()], [7], max_new_tokens=1)


def test_a_site_proxy_never_sees_reward_requests(server, monkeypatch):
    for name in ("HTTP_PROXY", "http_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    assert client(server).generate([chat()], [7], max_new_tokens=1)


def test_server_prompt_must_tokenize_like_the_local_processor(server):
    calls = []

    class Processor:
        def apply_chat_template(self, messages, **kwargs):
            return "rendered"

        def __call__(self, **kwargs):
            calls.append(kwargs)
            return {"input_ids": np.array([[1, 2, 3]])}

    class Adapter:
        processor = Processor()
        engine_processor_kwargs: ClassVar[dict] = {"do_resize": False}

        def render(self, prompt, messages):
            return prompt.render(self.processor, messages)

    prompt = PromptSpec(user="u")
    reward = client(server, render=lambda messages: Adapter().render(prompt, messages))
    check_server_prompt(reward, Adapter(), prompt, chat())
    (call,) = calls
    assert call["text"] == ["rendered"] and len(call["images"]) == 1
    assert call["images_kwargs"] == {"do_resize": False}
    body = server.requests[0][1]
    assert body["text"] == "rendered" and body["return_prompt_token_ids"] is True
    server.prompt_tokens = [1, 2, 4]
    with pytest.raises(SglangRewardError, match="tokenizes the protocol's prompt"):
        check_server_prompt(reward, Adapter(), prompt, chat())


def sparse_cfg(**server):
    """The sparse group's section with ``server`` over its server settings."""
    reward = OmegaConf.merge(
        reward_defaults("sparse"),
        {
            "protocol": protocol_path("realworld", "sparse"),
            "model": {"path": "/your/path/checkpoint"},
        },
        {"server": server},
    )
    return OmegaConf.create(
        {
            "env": {"train": {"env_type": "realworld", "embodiment_path": None}},
            "reward_model": reward,
        }
    )


@pytest.fixture
def endpoints(server):
    peer = FakeSglangServer()
    try:
        yield server, peer
    finally:
        peer.close()


@pytest.fixture
def executor(endpoints):
    cfg = sparse_cfg(urls=[s.url for s in endpoints]).reward_model
    adapter = SimpleNamespace(
        render=lambda prompt, messages: render(messages),
        engine_processor_kwargs={},
        processor=lambda **kwargs: {"input_ids": np.array([[1, 2, 3]])},
    )
    engine = SglangRewardExecutor(cfg, adapter=adapter, prompt=PromptSpec(user="judge"))
    try:
        yield engine
    finally:
        engine.close()


def test_mismatched_second_endpoint_prevents_scoring(executor, endpoints):
    first, second = endpoints
    second.prompt_tokens = [4, 5, 6]
    with pytest.raises(SglangRewardError, match="tokenizes") as error:
        executor.next_token_logprobs([chat()], [12, 11])
    assert second.url in str(error.value)
    for server in endpoints:
        assert len(server.requests) == 1
        assert server.requests[0][1]["return_prompt_token_ids"]
    # A failed probe cannot unlock scoring or advance the rotation.
    second.prompt_tokens = first.prompt_tokens
    executor.next_token_logprobs([chat()], [12, 11])
    executor.generate([chat()], [7], 9)
    assert first.requests[-1][1]["token_ids_logprob"] == [12, 11]
    assert second.requests[-1][1]["sampling_params"]["max_new_tokens"] == 9


def test_concurrent_scorers_probe_each_endpoint_once(executor, endpoints):
    with ThreadPoolExecutor(2) as pool:
        generate = pool.submit(executor.generate, [chat()], [7], 9)
        tokens = pool.submit(executor.next_token_logprobs, [chat()], [12, 11])
        assert generate.result()[0]["token_ids"] == [5, 6, 7]
        assert tokens.result().shape == (1, 2)
    for server in endpoints:
        assert len(server.requests) == 2
        assert server.requests[0][1]["return_prompt_token_ids"]
        assert "return_prompt_token_ids" not in server.requests[1][1]


def test_server_urls_are_validated():
    cfg = sparse_cfg(urls=["http://node:8000", "https://other:1"])
    normalize_reward_model_cfg(cfg)
    assert list(cfg.reward_model.server.urls) == ["http://node:8000", "https://other:1"]
    for bad in (
        [],
        ["node:8000"],
        ["http://a", "http://a"],
        ["http://a", "http://a/"],
        "http://a",
    ):
        with pytest.raises(ValueError, match=r"server\.urls"):
            normalize_reward_model_cfg(sparse_cfg(urls=bad))
    with pytest.raises(ValueError, match=r"Unknown reward_model\.server settings"):
        normalize_reward_model_cfg(sparse_cfg(urls=["http://a"], port=1))


def test_the_kv_pool_holds_exactly_one_microbatch_of_max_length_prompts():
    cfg = section("rubric")
    cfg.inference_micro_batch_size, cfg.max_length = 1, 32768
    arguments = _arguments(cfg, host="h", port=1)
    assert option_value(arguments, "--max-running-requests") == "1"
    assert option_value(arguments, "--max-total-tokens") == "32768"
    # A startup bound, not a reservation: the pools above are the footprint.
    assert option_value(arguments, "--mem-fraction-static") == "0.95"


def test_released_weights_are_backed_up():
    arguments = _arguments(section("rubric", release_weights=True), host="h", port=1)
    assert "--enable-weights-cpu-backup" in arguments


def test_a_server_spans_gpus_per_server_pipeline_stages():
    cfg = sparse_cfg(options={"engine_args": {"pp_size": 2}}, gpus_per_server=2)
    normalize_reward_model_cfg(cfg)
    assert cfg.reward_model.server.gpus_per_server == 2
    plain = sparse_cfg()
    normalize_reward_model_cfg(plain)
    assert plain.reward_model.server.gpus_per_server == 1
    for server, message in (
        ({"gpus_per_server": 2}, "pp_size"),
        ({"options": {"engine_args": {"pp_size": 2}}}, "pp_size"),
        ({"gpus_per_server": 0}, "positive integer"),
        ({"urls": ["http://a"], "gpus_per_server": 2}, "running ones"),
    ):
        with pytest.raises(ValueError, match=message):
            normalize_reward_model_cfg(sparse_cfg(**server))
