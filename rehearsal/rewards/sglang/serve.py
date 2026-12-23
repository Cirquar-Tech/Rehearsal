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

"""The ``sglang.launch_server`` command of a ``reward_model`` section.

One server serves one reward model through SGLang's native ``/generate`` API
(:mod:`rehearsal.rewards.sglang.http`), in this interpreter. Its arguments follow
from the validated section and the protocol: the checkpoint, the images one
prompt carries, the multimodal processor arguments and
``reward_model.server.options``. Every server starts with SGLang's memory
saver, so it can release its KV cache and CUDA graphs outside rollouts and
resume them; with ``release_weights`` it also keeps a CPU copy of its
weights, so it can release those too and resume them unchanged.

Training launches the servers itself (:mod:`rehearsal.services.reward_server`).
Start one by hand, for ``reward_model.server.urls``::

    python -m rehearsal.rewards.sglang.serve <example> [overrides ...] --gpu 0 --port 8000
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from rehearsal.core.reward import SRTSpec
from rehearsal.rewards import reward_spec
from rehearsal.rewards.common import model_path, plain_dict

SERVER = Path(__file__).with_name("server.py")
#: The served model name; the native API needs none in requests.
SERVED_MODEL = "reward"
#: Parent variables a server must not inherit: the training runtime's
#: distributed setup and the world model's Diffusion plug-in. Paths, toolkit
#: and cache settings pass through.
_PARENT_ONLY = {
    "RANK",
    "LOCAL_RANK",
    "WORLD_SIZE",
    "LOCAL_WORLD_SIZE",
    "GROUP_RANK",
    "ROLE_RANK",
    "ROLE_WORLD_SIZE",
    "SGLANG_EXTERNAL_MODEL_PACKAGE",
}
_PARENT_ONLY_PREFIXES = ("RAY_", "MASTER_", "TORCHELASTIC_")

#: ``--mem-fraction-static``: the share of the GPU memory free when the server
#: loads that its weights and fixed pools may fill before SGLang refuses to
#: start. The KV pool is sized explicitly, so this allocates nothing.
STARTUP_MEMORY_BOUND = 0.95


def server_options(cfg: Any) -> dict[str, Any]:
    """The section's validated ``server.options``."""
    return plain_dict(cfg["server"]["options"])


def run_server_section(cfg: Any) -> tuple[Any, SRTSpec]:
    """Return one validated section and the SRT requirements of all its users.

    The mixed-config validator checked the shared options. Size the server
    for the largest number of images any of those protocols can send.
    """
    from rehearsal.embodiment_config import EmbodimentConfigs

    return _server_section(EmbodimentConfigs(cfg))


def _server_section(robots) -> tuple[Any, SRTSpec]:
    first, *others = robots.values()
    shape = reward_spec(first).srt
    if shape is None:
        raise ValueError(f"Reward {first.reward_model.type!r} does not use SGLang SRT.")
    for sub in others:
        other = reward_spec(sub).srt
        if other.images_per_prompt > shape.images_per_prompt:
            shape = other
    return first.reward_model, shape


def _flag(key: str, value: Any) -> list[str]:
    name = "--" + key.replace("_", "-")
    if value is True:
        return [name]
    if isinstance(value, (Mapping, list)):
        return [name, json.dumps(value)]
    return [name, str(value)]


def server_arguments(cfg: Any, *, host: str, port: int, shape: SRTSpec) -> list[str]:
    """``sglang.launch_server`` arguments of a validated ``reward_model`` section.

    ``shape`` is the plugin's request contract from :func:`run_server_section`.
    """
    options = server_options(cfg)
    batch = int(cfg["inference_micro_batch_size"])
    max_length = int(cfg["max_length"])
    arguments = [
        *_flag("model_path", model_path(cfg)),
        *_flag("tokenizer_path", model_path(cfg)),
        *_flag("served_model_name", SERVED_MODEL),
        *_flag("host", host),
        *_flag("port", port),
        *_flag("tp_size", 1),
        *_flag("context_length", max_length),
        *_flag("max_running_requests", batch),
        # The KV pool holds exactly one microbatch of max_length prompts; the
        # linear-attention state pool follows max_running_requests. Nothing
        # else is reserved, so the server takes weights + these pools.
        *_flag("max_total_tokens", batch * max_length),
        # Not a reservation: with the KV pool fixed above, SGLang only checks at
        # startup that the weights and pools fit within this share of the GPU
        # memory free at load time.
        *_flag("mem_fraction_static", STARTUP_MEMORY_BOUND),
        *_flag("chunked_prefill_size", options["chunked_prefill_size"]),
        # No prefix reuse between prompts, as in a fresh forward per prompt.
        *_flag("disable_radix_cache", True),
        *_flag("enable_memory_saver", True),
        # Unset sampling parameters never come from generation_config.json.
        *_flag("sampling_defaults", "openai"),
        *_flag("log_level_http", "warning"),
    ]
    if shape.images_per_prompt:
        arguments += _flag("enable_multimodal", True)
        arguments += _flag("mm_process_config", {"image": shape.processor_kwargs})
        arguments += _flag(
            "limit_mm_data_per_request", {"image": shape.images_per_prompt}
        )
        arguments += _flag("mm_preprocess_cache_size_mb", 0)
    if options["release_weights"]:
        # Released weights must come back: keep a CPU copy while released.
        arguments += _flag("enable_weights_cpu_backup", True)
    # SGLang's default prefill graphs (the breakable backend) refuse the memory
    # saver, so prefill always runs eager; only decode is captured.
    arguments += _flag("cuda_graph_backend_prefill", "disabled")
    if shape.fp32_lm_head:
        arguments += _flag("enable_fp32_lm_head", True)
    if options["cuda_graph"]:
        arguments += _flag("cuda_graph_max_bs_decode", batch)
    else:
        arguments += _flag("cuda_graph_backend_decode", "disabled")
    for key, value in options["engine_args"].items():
        arguments += _flag(key, value)
    return arguments


#: How long a launched server keeps an idle HTTP connection open.
KEEP_ALIVE_SECONDS = 86400


def server_environment(gpus: str, parent: int | None = None) -> dict[str, str]:
    """The server's environment: this process's, on ``gpus``.

    The launch environment provides the toolkit (``PATH``, ``LD_LIBRARY_PATH``,
    ``CUDA_HOME``); it passes through unchanged. With ``parent``, the server
    exits with that process.

    The server keeps idle HTTP connections open for a day
    (``SGLANG_TIMEOUT_KEEP_ALIVE``, unless the launch environment sets it).
    SGLang's default of 5 s closes the reward client's pooled connections
    between batches, and a request sent on one as it closes fails with
    ``RemoteDisconnected``: scoring after generation, which renders each
    batch's 40-frame windows on the CPU between requests, failed this way.
    """
    environment = {
        key: value
        for key, value in os.environ.items()
        if key not in _PARENT_ONLY and not key.startswith(_PARENT_ONLY_PREFIXES)
    }
    environment.update(
        CUDA_VISIBLE_DEVICES=gpus,
        # A reward server loads only local files.
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        # Release the CUDA graph pool with the weights and the KV cache.
        SGLANG_MEMORY_SAVER_CUDA_GRAPH="true",
    )
    environment.setdefault("SGLANG_TIMEOUT_KEEP_ALIVE", str(KEEP_ALIVE_SECONDS))
    if parent is not None:
        environment["REHEARSAL_SGLANG_PARENT_PID"] = str(parent)
    return environment


def server_command(cfg: Any, *, host: str, port: int, shape: SRTSpec) -> list[str]:
    # Isolated mode: neither the script's directory nor PYTHONPATH can shadow
    # SGLang's or the standard library's modules.
    return [
        sys.executable,
        "-I",
        str(SERVER),
        *server_arguments(cfg, host=host, port=port, shape=shape),
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("recipe")
    parser.add_argument("overrides", nargs="*")
    parser.add_argument("--gpu", required=True, help="CUDA_VISIBLE_DEVICES value")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    from rehearsal.embodiment_config import EmbodimentConfigs, resolve_config
    from rehearsal.examples import compose_example
    from rehearsal.rewards.config import (
        normalize_reward_model_cfg,
        validate_shared_reward,
    )

    robots = EmbodimentConfigs(
        resolve_config(compose_example(args.recipe, args.overrides))
    )
    for member in robots.values():
        normalize_reward_model_cfg(member)
    validate_shared_reward(robots)
    section, shape = _server_section(robots)
    command = server_command(section, host=args.host, port=args.port, shape=shape)
    environment = server_environment(args.gpu)
    print(" ".join(command), file=sys.stderr, flush=True)
    os.execve(command[0], command, environment)


if __name__ == "__main__":
    main()
