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
#
# This file includes third-party code used under the Apache License,
# Version 2.0 (licenses/LICENSE-Apache-2.0.txt; see THIRD_PARTY_NOTICES.md),
# and keeps their notices:
# Copyright 2023-2024 SGLang Team
# Portions derived from SGLang (https://github.com/sgl-project/sglang),
# licensed under the Apache License, Version 2.0.
# This file has been modified from its original version by Cirquar Technologies.

"""SGLang modules outside a server, for tests and parity checks.

SGLang's model classes read process-global state (the model-parallel groups and
the global server arguments) when they are constructed. :func:`init_single_process`
sets up a one-process world the way SGLang's own unit tests do (adapted
from ``sglang/multimodal_gen/test/unit/conftest.py``, Apache-2.0);
:func:`set_unit_server_args` sets only the server arguments, which is all a
pipeline stage reads. The model-parallel groups live on SGLang's platform
device, which SGLang picks when it is imported (CUDA whenever NVML sees a GPU,
even one hidden by ``CUDA_VISIBLE_DEVICES``). CPU tests explicitly select
SGLang's CPU platform before importing its runtime.

That state leaks into later test modules when it is left behind: tests that
check ``torch.distributed.is_initialized()`` reduce CPU tensors on NCCL, and
launched subprocesses inherit a port that is still bound. A test module that
sets it records :func:`module_state` first and hands it to
:func:`restore_module_state` when it ends.

SGLang's fused operations dispatch to CUDA (or Triton) kernels; some have no
CPU implementation at all. :func:`use_reference_ops` routes every custom
operation of a module tree to plain PyTorch with the documented semantics, so
a model's wiring can be compared in float32 on any device.
"""

from __future__ import annotations

import os
import types
from typing import Any

import torch

from rehearsal.utils.ports import reserve_port

_ENVIRONMENT = ("MASTER_ADDR", "MASTER_PORT", "RANK", "LOCAL_RANK", "WORLD_SIZE")


def _unit_server_args() -> Any:
    pipeline_config = types.SimpleNamespace(
        dit_precision="bfloat16", vae_precision="bfloat16"
    )
    return types.SimpleNamespace(
        attention_backend=None,
        attention_backend_config=None,
        comfyui_mode=False,
        disable_autocast=False,
        enable_cfg_parallel=False,
        enable_breakable_cuda_graph=False,
        enable_layerwise_nvtx_marker=False,
        enable_torch_compile=False,
        kv_gather_degree=1,
        sp_split_auto=False,
        model_loaded={},
        model_paths={},
        pipeline_config=pipeline_config,
    )


def set_unit_server_args() -> None:
    """Set SGLang's global server arguments for unit tests; existing ones are kept."""
    from sglang.multimodal_gen.runtime import server_args as server_args_module

    if server_args_module._global_server_args is None:
        server_args_module.set_global_server_args(_unit_server_args())


def init_single_process() -> None:
    """Initialize SGLang's model-parallel state and global server arguments for one process.

    Safe to call more than once; existing state is kept.
    """
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        maybe_init_distributed_environment_and_model_parallel,
        model_parallel_is_initialized,
    )

    if not model_parallel_is_initialized():
        for key, value in (
            ("MASTER_ADDR", "127.0.0.1"),
            ("MASTER_PORT", str(reserve_port())),
            ("RANK", "0"),
            ("LOCAL_RANK", "0"),
            ("WORLD_SIZE", "1"),
        ):
            os.environ.setdefault(key, value)
        maybe_init_distributed_environment_and_model_parallel(tp_size=1, sp_size=1)
    set_unit_server_args()


def module_state() -> dict[str, Any]:
    """SGLang's one-process state before a test module runs."""
    from sglang.multimodal_gen.runtime import server_args as server_args_module
    from sglang.multimodal_gen.runtime.distributed import parallel_state

    return {
        "initialized": parallel_state.model_parallel_is_initialized(),
        "server_args": server_args_module._global_server_args,
        "environment": {name: os.environ.get(name) for name in _ENVIRONMENT},
    }


def restore_module_state(state: dict[str, Any]) -> None:
    """Restore the state :func:`module_state` recorded, destroying what was created since."""
    from sglang.multimodal_gen.runtime.distributed import parallel_state
    from sglang.multimodal_gen.runtime.server_args import (
        server_args as server_args_impl,
    )

    if not state["initialized"] and parallel_state.model_parallel_is_initialized():
        parallel_state.destroy_model_parallel()
        parallel_state.destroy_distributed_environment()
    # The package forwards ``_global_server_args`` to this module's global;
    # assigning it on the package would shadow the forwarding.
    server_args_impl._global_server_args = state["server_args"]
    for name, value in state["environment"].items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


def _norm_scale_shift(
    self: Any, x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor
):
    normalized = self.norm(x.float())
    return (normalized * (1 + scale.float()) + shift.float()).to(x.dtype)


def _scale_residual_norm_scale_shift(
    self: Any,
    residual: torch.Tensor,
    x: torch.Tensor,
    gate: Any,
    shift: Any,
    scale: Any,
):
    total = residual + (x if isinstance(gate, int) else x * gate)
    normalized = self.norm(total.float())
    return (normalized * (1 + scale.float()) + shift.float()).to(x.dtype), total


def use_reference_ops(module: torch.nn.Module) -> torch.nn.Module:
    """Route every SGLang custom operation of ``module`` to plain PyTorch.

    Fused norm + modulation operations get a float32 reference of their
    documented semantics; every other custom operation runs its
    ``forward_native``. Returns ``module``.
    """
    from sglang.multimodal_gen.runtime.layers.custom_op import CustomOp
    from sglang.multimodal_gen.runtime.layers.layernorm import (
        _NormScaleShift,
        _ScaleResidualNormScaleShift,
    )

    for child in module.modules():
        if isinstance(child, _NormScaleShift):
            child._forward_method = types.MethodType(_norm_scale_shift, child)
        elif isinstance(child, _ScaleResidualNormScaleShift):
            child._forward_method = types.MethodType(
                _scale_residual_norm_scale_shift, child
            )
        elif isinstance(child, CustomOp):
            child._forward_method = child.forward_native
    return module
