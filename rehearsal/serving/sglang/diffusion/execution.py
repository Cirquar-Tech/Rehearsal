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

"""Represent one SGLang branch and report runtime precision and compilation state."""

from __future__ import annotations

from typing import Any, Mapping, NamedTuple

import torch


class GroupMember(NamedTuple):
    """One request of a scheduler group.

    Attributes:
        request_id: Scheduler request ID.
        params: Sampling parameters: ``prompt``, ``seed`` and the signature fields.
        inputs: The request arrays from the model-specific key in ``Req.extra``.
    """

    request_id: str
    params: Any
    inputs: Mapping[str, Any]


def numerics_flags() -> dict[str, bool]:
    """Global Torch precision switches that change BF16 results.

    SGLang workers enable cuDNN TF32 and reduced-precision reductions; an exact
    replay outside SGLang must use the same switches.
    """
    matmul = torch.backends.cuda.matmul
    return {
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "matmul_allow_tf32": bool(matmul.allow_tf32),
        "allow_bf16_reduced_precision_reduction": bool(
            matmul.allow_bf16_reduced_precision_reduction
        ),
        "allow_fp16_reduced_precision_reduction": bool(
            matmul.allow_fp16_reduced_precision_reduction
        ),
    }


def compiled_graph_count() -> int:
    """Number of graphs Dynamo compiled in this process so far."""
    try:
        from torch._dynamo.utils import counters
    except ImportError:  # pragma: no cover - Torch without Dynamo
        return 0
    return int(counters["stats"].get("unique_graphs", 0))
