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

"""CPU-only validation of the SGLang server options, for any reward model."""

import math
from collections.abc import Mapping
from typing import Any

#: ``reward_model.server.options``; every one is set by the reward model's
#: config group (``configs/reward_model/{sparse,rubric}.yaml``).
OPTION_KEYS = frozenset(
    {
        "chunked_prefill_size",
        "cuda_graph",
        "release_weights",
        "timeout_seconds",
        "engine_args",
    }
)
#: Server arguments the launch derives itself; ``engine_args`` must not set them.
DERIVED_ARGUMENTS = frozenset(
    {
        "model_path",
        "tokenizer_path",
        "served_model_name",
        "host",
        "port",
        "tp_size",
        # The host owns model selection and the device layout. SRT also
        # accepts long-form aliases for these options.
        "model",
        "tp",
        "pp",
        "tensor_parallel_size",
        "pipeline_parallel_size",
        "dp_size",
        "data_parallel_size",
        "base_gpu_id",
        "gpu_id_step",
        "node_rank",
        "nnodes",
        "log_level_http",
        "context_length",
        "max_running_requests",
        "max_total_tokens",
        "mem_fraction_static",
        "chunked_prefill_size",
        "enable_memory_saver",
        "enable_weights_cpu_backup",
        "enable_multimodal",
        "mm_process_config",
        "limit_mm_data_per_request",
        "mm_preprocess_cache_size_mb",
        "disable_radix_cache",
        "sampling_defaults",
        "cuda_graph_backend_decode",
        "cuda_graph_backend_prefill",
        "cuda_graph_max_bs_decode",
        "enable_fp32_lm_head",
    }
)


def _positive_int(options: dict, key: str) -> None:
    if type(options[key]) is not int or options[key] < 1:
        raise ValueError(
            f"reward_model.server.options.{key} must be a positive integer."
        )


def sglang_options(value: Mapping[str, Any]) -> dict[str, Any]:
    """Check the TP=1 server settings without loading any GPU packages.

    ``engine_args`` passes model-specific server arguments to
    ``sglang.launch_server`` (for example ``linear_attn_backend``); it cannot
    set an argument the launch derives (:data:`DERIVED_ARGUMENTS`).
    """
    if not isinstance(value, Mapping) or set(value) != OPTION_KEYS:
        raise ValueError(
            f"reward_model.server.options must set exactly {sorted(OPTION_KEYS)}, "
            f"got {sorted(value) if isinstance(value, Mapping) else value!r}."
        )
    options = dict(value)
    number = options["timeout_seconds"]
    if (
        isinstance(number, bool)
        or not isinstance(number, (int, float))
        or not math.isfinite(number)
        or number <= 0
    ):
        raise ValueError(
            "reward_model.server.options.timeout_seconds must be finite and positive."
        )
    _positive_int(options, "chunked_prefill_size")
    for key in ("cuda_graph", "release_weights"):
        if type(options[key]) is not bool:
            raise ValueError(f"reward_model.server.options.{key} must be boolean.")
    engine_args = options["engine_args"]
    if not isinstance(engine_args, Mapping) or not all(
        isinstance(key, str) for key in engine_args
    ):
        raise ValueError("reward_model.server.options.engine_args must be a mapping.")
    for key, item in engine_args.items():
        # Only the CLI renderer turns Python option names into flags.
        if not key.isidentifier() or not key.islower():
            raise ValueError(
                f"reward_model.server.options.engine_args expects snake_case keys, got {key!r}."
            )
        if key == "pp_size" and (type(item) is not int or item < 1):
            raise ValueError(
                "reward_model.server.options.engine_args.pp_size must be a positive integer."
            )
        # A switch is set with true; false would silently mean "not given".
        if item is False or item is None:
            raise ValueError(
                f"reward_model.server.options.engine_args.{key}: give a value "
                "or true for a switch; leave a default out instead of false/null."
            )
    derived = sorted(set(engine_args) & DERIVED_ARGUMENTS)
    if derived:
        raise ValueError(
            f"reward_model.server.options.engine_args cannot set {derived}; "
            "the launch derives them from the reward_model section."
        )
    options["engine_args"] = dict(engine_args)
    return options
