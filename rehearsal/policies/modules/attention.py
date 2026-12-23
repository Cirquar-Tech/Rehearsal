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

"""Consistent attention dispatch for action and value forwards."""

import torch
from torch import nn
from torch.nn.attention import SDPBackend

#: The kernels ``scaled_dot_product_attention`` starts a PyTorch 2.14 process
#: with: every one enabled, tried in this order.
DEFAULT_SDPA_BACKENDS = (
    SDPBackend.FLASH_ATTENTION,
    SDPBackend.EFFICIENT_ATTENTION,
    SDPBackend.MATH,
    SDPBackend.CUDNN_ATTENTION,
    SDPBackend.OVERRIDEABLE,
)

#: Whether this process's first CUDA attention ran (:func:`use_default_sdpa_kernels`).
_CUDA_ATTENTION_STARTED = False


def use_default_sdpa_kernels(device: torch.device | None = None) -> None:
    """Make ``scaled_dot_product_attention`` pick :data:`DEFAULT_SDPA_BACKENDS`,
    in that order, whatever ran in the process before.

    Two things change the choice process-wide:

    - Imported libraries: SGLang's diffusion runtime, which the rollout
      worker's world-model client imports, disables cuDNN attention and moves
      it to the front. In the rollout worker the policy then sampled other
      actions than the same weights elsewhere (up to 3e-3 apart),
      so evaluation episodes diverged from a standalone run and the rollout
      and the trainer used different kernels.
    - PyTorch itself: on Hopper its first CUDA attention of a process moves
      cuDNN attention to the front, once (``check_prefer_cudnn_attention``;
      ``TORCH_CUDNN_SDPA_DEPRIORITIZED=1`` opts out). Resetting before that
      call can leave the first forward on a different kernel from later ones.
      On a CUDA ``device`` the first call therefore runs one tiny attention
      on zeros (the random streams are untouched) before the reset.

    The policy calls this before every forward; the setting stays, so the
    backward's activation recomputation picks the same kernels as the forward
    (a setting scoped to the forward made the recomputed attention differ:
    ``CheckpointError``).
    """
    global _CUDA_ATTENTION_STARTED
    from torch.nn.attention import _sdpa_kernel

    if not _CUDA_ATTENTION_STARTED and device is not None and device.type == "cuda":
        zeros = torch.zeros(1, 1, 8, 64, device=device, dtype=torch.bfloat16)
        nn.functional.scaled_dot_product_attention(zeros, zeros, zeros)
        _CUDA_ATTENTION_STARTED = True
    _sdpa_kernel(DEFAULT_SDPA_BACKENDS, set_priority=True)
