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

"""GigaWorld compilation and per-branch memory preparation for the diffusion worker."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import torch


def compile_blocks(transformer: torch.nn.Module, max_group_size: int) -> None:
    """``torch.compile`` every transformer block in place (``dynamic=False``).

    The module tree and parameter names stay unchanged. All blocks share one
    graph per input shape, and a served shape only varies with the group size,
    so the recompile limit is raised to cover ``1..max_group_size`` per served
    embodiment with room to spare. The blocks compile in Inductor's
    deterministic mode (bound to these compilations, not set globally): kernel
    configurations come from heuristics instead of on-device timing, so every
    process (each replica, an in-process replay) compiles the same kernels.
    SGLang workers keep their own compile cache, so timed choices would
    otherwise differ between processes.
    """
    import torch._dynamo.config as dynamo

    dynamo.recompile_limit = max(dynamo.recompile_limit, 2 * max_group_size + 8)
    for block in transformer.blocks:
        block.compile(dynamic=False, options={"deterministic": True})


def branch_memory(
    pipe: Any, embodiment: str, inputs: Mapping[str, Any]
) -> torch.Tensor:
    """``[1, C, 1 + history, h, w]`` memory of one request in the pipeline's dtype.

    The memory the request carries, else its history and first frame encoded
    by ``encode_memory`` for this branch alone, else the empty memory of an
    episode's first frame.
    """
    memory = inputs.get("memory")
    if memory is not None:
        return torch.from_numpy(np.ascontiguousarray(memory)).to(
            pipe.device, pipe.dtype
        )[None]
    history, first = inputs.get("history_frames"), inputs.get("first_frame")
    if history is None and first is None:
        return pipe.empty_memory(1, embodiment)
    return pipe.encode_memory(
        embodiment,
        torch.from_numpy(inputs["frames"])[None],
        None if history is None else torch.from_numpy(history)[None],
        None if first is None else torch.from_numpy(first)[None],
    )
