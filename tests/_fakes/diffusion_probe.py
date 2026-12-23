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

"""A tiny VLA-style plugin with real CUDA weights and an ordinary SGLang stage."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import torch
from safetensors.torch import load_file
from sglang.multimodal_gen.configs.pipeline_configs.base import (
    ModelTaskType,
    PipelineConfig,
)
from sglang.multimodal_gen.configs.sample.action import ActionSamplingParams
from sglang.multimodal_gen.registry import register_pipeline
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch

from rehearsal.serving.sglang.diffusion.group import GroupStage


@dataclass
class ProbeConfig(PipelineConfig):
    task_type: ModelTaskType = ModelTaskType.VLA_ACTION
    supported_task_types: ClassVar[tuple[ModelTaskType, ...]] = (
        ModelTaskType.VLA_ACTION,
    )
    should_use_guidance: bool = False
    enable_autocast: bool = False
    supports_auto_residency: bool = False

    def supports_dynamic_batching(self):
        return True

    def supports_native_grouped_requests(self):
        return True

    def supports_action_endpoint(self):
        return False

    def estimate_request_cost(self, batch):
        return 1.0


@dataclass
class ProbeParams(ActionSamplingParams):
    num_inference_steps: int = 1
    width: int = 16
    height: int = 16


class LinearStage(GroupStage):
    creates_group = True

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward_group(self, state, batches, server_args):
        inputs = torch.tensor(
            [batch.extra["value"] for batch in batches],
            device="cuda",
            dtype=torch.float32,
        )
        y = self.model(inputs[:, None].expand(-1, 16)).sum(dim=1)
        return [
            OutputBatch(
                output=[{"pid": os.getpid(), "device": str(y.device), "sum": number}],
                metrics=batch.metrics,
            )
            for number, batch in zip(y.tolist(), batches, strict=True)
        ]


class RehearsalCudaProbePipeline(ComposedPipelineBase):
    pipeline_name = "RehearsalCudaProbePipeline"
    pipeline_config_cls = ProbeConfig
    sampling_params_cls = ProbeParams
    _required_config_modules: ClassVar[list[str]] = ["transformer"]

    def load_modules(self, server_args, loaded_modules=None):
        layer = torch.nn.Linear(16, 16, bias=False, dtype=torch.float32)
        layer.load_state_dict(
            load_file(
                str(
                    Path(self.model_path)
                    / "transformer"
                    / "diffusion_pytorch_model.safetensors"
                )
            )
        )
        return {"transformer": layer.eval().requires_grad_(False).cuda()}

    def create_pipeline_stages(self, server_args):
        self.add_stage(LinearStage(self.get_module("transformer")), "linear_probe")


def request(server_args, request_id, value):
    from sglang.multimodal_gen.runtime.entrypoints.utils import prepare_request

    params = ProbeParams(
        request_id=request_id, prompt="probe", seed=1, output_file_name="probe"
    )
    params._adjust(server_args)
    req = prepare_request(server_args, params)
    req.extra["value"] = value
    return req


register_pipeline(
    RehearsalCudaProbePipeline,
    sampling_param_cls=ProbeParams,
    pipeline_config_cls=ProbeConfig,
    model_detectors=[
        lambda name: name == RehearsalCudaProbePipeline.pipeline_name.lower()
    ],
    overwrite=True,
)
