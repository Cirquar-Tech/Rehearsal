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

"""Instance-local Qwen vision compatibility with classic FSDP tensor views."""

from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel


class FSDPCompatibleQwenVision(Qwen3_5VisionModel):
    """Read the live tensor view instead of enumerating flattened parameters."""

    @property
    def dtype(self):
        return self.patch_embed.proj.weight.dtype


def adapt_qwen_vision(backbone):
    """Preserve all weights/keys and modify only this critic's vision instance."""
    if not isinstance(backbone.visual, Qwen3_5VisionModel):
        raise TypeError("Qwen critic requires the reviewed Qwen3.5 vision module.")
    backbone.visual.__class__ = FSDPCompatibleQwenVision


def use_vision_attention(backbone, implementation: str) -> None:
    """Select the attention of this critic's vision tower (loaded with sdpa).

    With sdpa every block attends each image on its own, after reading the
    image lengths back from the GPU; ``flash_attention_3`` attends all images
    of the batch in one varlen call. The language model keeps sdpa.
    """
    if implementation == "sdpa":
        return
    if implementation != "flash_attention_3":
        raise ValueError(f"Unknown critic vision attention {implementation!r}.")
    from transformers.utils import is_flash_attn_3_available

    if not is_flash_attn_3_available():
        raise ValueError(
            "critic.vision_attn_implementation=flash_attention_3 needs the "
            "flash_attn_3 package and a Hopper GPU."
        )
    backbone.visual.config._attn_implementation = implementation
