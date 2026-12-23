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
# Portions derived from openpi (Physical Intelligence),
# licensed under the Apache License, Version 2.0.
# This file has been modified from its original version by Cirquar Technologies.

"""REHEARSAL's OpenPI entry point for the unified Transformers 5 runtime."""

from openpi.models import gemma as openpi_gemma
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from torch import nn

from rehearsal.policies.openpi.transformers5_compat import PaliGemmaWithExpertModel


class PI0PytorchCompat(PI0Pytorch):
    """OpenPI PI0/PI0.5 using REHEARSAL's private Transformers 5 components."""

    def __init__(self, config):
        nn.Module.__init__(self)
        self.config = config
        self.pi05 = config.pi05
        paligemma_config = openpi_gemma.get_config(config.paligemma_variant)
        action_expert_config = openpi_gemma.get_config(config.action_expert_variant)
        self.paligemma_with_expert = PaliGemmaWithExpertModel(
            paligemma_config,
            action_expert_config,
            use_adarms=[False, True] if self.pi05 else [False, False],
            # FP32 parameters from construction on (computed in bf16), so
            # loaded weights never pass through bf16.
            precision="float32",
        )
        self.action_in_proj = nn.Linear(32, action_expert_config.width)
        self.action_out_proj = nn.Linear(action_expert_config.width, 32)
        if self.pi05:
            self.time_mlp_in = nn.Linear(
                action_expert_config.width, action_expert_config.width
            )
            self.time_mlp_out = nn.Linear(
                action_expert_config.width, action_expert_config.width
            )
        else:
            self.state_proj = nn.Linear(32, action_expert_config.width)
            self.action_time_mlp_in = nn.Linear(
                2 * action_expert_config.width, action_expert_config.width
            )
            self.action_time_mlp_out = nn.Linear(
                action_expert_config.width, action_expert_config.width
            )
        self.gradient_checkpointing_enabled = False
