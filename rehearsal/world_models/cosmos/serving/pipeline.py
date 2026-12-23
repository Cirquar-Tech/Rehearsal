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

"""Cosmos3 forward-dynamics world model as an SGLang Diffusion 0.5.22 pipeline.

SGLang's component loaders load every model from the model directory the
engine writes over a converted checkpoint
(:mod:`~rehearsal.world_models.cosmos.serving.manifest`, :mod:`rehearsal.world_models.cosmos.config`):
the Cosmos3 DiT (:class:`~rehearsal.world_models.cosmos.serving.dit.CosmosWMTransformer`,
SGLang's ``Cosmos3OmniTransformer`` subclass resolved through
``ModelRegistry``), SGLang's ``AutoencoderKLWan``, the text tokenizer and
SGLang's ``FlowUniPCMultistepScheduler``. The pipeline is six stages
(:mod:`~rehearsal.world_models.cosmos.serving.stages`).

Each SGLang request is one branch. Requests group when their sampling
signature (protocol, views, canvas, action steps, steps, shift) matches; task text and
seed stay per request. Per-request arrays travel in ``Req.extra["cosmos_wm"]``;
every request returns one ``(frames, states, info)`` tuple.

As for Saros, the configuration overrides three SGLang defaults that break a
grouped external model: dynamic batching is allowed, image conditioning is
declared batchable (inputs never use ``image_path``), and every request costs
one branch.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, ClassVar

from sglang.multimodal_gen.configs.pipeline_configs.base import ModelTaskType
from sglang.multimodal_gen.configs.pipeline_configs.cosmos3 import Cosmos3Config
from sglang.multimodal_gen.configs.sample.action import ActionSamplingParams
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

from ..contracts import load_contract, load_protocols
from .conditioners import make_conditioner
from .contract import (
    DEFAULT_NUM_INFERENCE_STEPS,
    DEFAULT_SIGMA_SHIFT,
    INPUT_KEY,
    PIPELINE_NAME,
    CosmosBranch,
    request_signature,
    warmup_branch,
)
from .execution import Protocol, Runtime
from .manifest import DIT_CLASS_NAME, DIT_ENTRY
from .stages import (
    CosmosConditionEncodeStage,
    CosmosDecodeStage,
    CosmosDenoiseStage,
    CosmosOutputStage,
    CosmosRequestStage,
    CosmosTextEncodingStage,
)

logger = init_logger(__name__)


@dataclass
class CosmosWMSGLangConfig(Cosmos3Config):
    """Server-wide settings; ``model_path`` is the engine's model directory.

    Attributes:
        checkpoint_path: The converted checkpoint directory (its serving
            contract ``cosmos_wm_serving.json``).
        warmup: Run every group size ``1..warmup_group_size`` once at startup.
        warmup_group_size: ``0`` uses ``batching_max_size``.
        stage_timings: Synchronize around every stage and return the stage
            durations in each reply's info.
    """

    task_type: ModelTaskType = ModelTaskType.VLA_ACTION
    supported_task_types: ClassVar[tuple[ModelTaskType, ...]] = (
        ModelTaskType.VLA_ACTION,
    )
    should_use_guidance: bool = False
    enable_autocast: bool = False
    # SGLang must not move modules between stages.
    supports_auto_residency: bool = False
    checkpoint_path: str = ""
    warmup: bool = True
    warmup_group_size: int = 0
    stage_timings: bool = False

    def validate_cosmos(self) -> None:
        """Validate the Cosmos-specific fields.

        Raises:
            ValueError: A field is missing or has the wrong type.
        """
        if not isinstance(self.checkpoint_path, str) or not self.checkpoint_path:
            raise ValueError("pipeline_config.checkpoint_path must be set")
        for name in ("warmup", "stage_timings"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"pipeline_config.{name} must be a bool")
        size = self.warmup_group_size
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError(
                "pipeline_config.warmup_group_size must be an integer >= 0"
            )

    def validate_server_args(self, server_args: Any) -> None:
        """Reject server settings the grouped stages do not support."""
        self.validate_cosmos()
        if server_args.batching_mode != "dynamic":
            raise ValueError("Cosmos WM serving requires batching_mode='dynamic'")
        if server_args.num_gpus != (server_args.dp_size or 1):
            raise ValueError(
                "Cosmos WM serving runs one replica per GPU: num_gpus == dp_size"
            )

    def supports_dynamic_batching(self) -> bool:
        # The base config allows dynamic batching only for T2I/T2V task types.
        return True

    def supports_native_grouped_requests(self) -> bool:
        return True

    def supports_batching_image_conditioning(self) -> bool:
        # Frames travel per request in Req.extra, never image_path.
        return True

    def estimate_request_cost(self, batch: Any) -> float:
        # Every request is one branch of its group's shape.
        return 1.0

    def supports_action_endpoint(self) -> bool:
        return False


@dataclass
class CosmosWMSamplingParams(ActionSamplingParams):
    """Request parameters; every field but ``prompt``/``seed`` groups requests."""

    num_inference_steps: int = DEFAULT_NUM_INFERENCE_STEPS
    sigma_shift: float = DEFAULT_SIGMA_SHIFT
    contract_id: str = ""
    views: int = 1
    height: int = 1
    width: int = 1
    action_steps: int = 1

    def _set_output_file_name(self) -> None:
        if self.output_file_name is None:
            self.output_file_name = "cosmos_wm_rollout"
        super()._set_output_file_name()


class CosmosWMPipeline(ComposedPipelineBase):
    """Frozen Cosmos3 forward dynamics on SGLang's DiT, VAE, tokenizer and scheduler."""

    pipeline_name = PIPELINE_NAME
    pipeline_config_cls = CosmosWMSGLangConfig
    sampling_params_cls = CosmosWMSamplingParams
    _required_config_modules: ClassVar[list[str]] = [
        "text_tokenizer",
        "vae",
        "transformer",
        "scheduler",
    ]

    def initialize_pipeline(self, server_args: ServerArgs) -> None:
        from .dit import CosmosWMTransformer

        config: CosmosWMSGLangConfig = server_args.pipeline_config
        config.validate_cosmos()
        transformer = self.get_module("transformer")
        if not isinstance(transformer, CosmosWMTransformer):
            raise TypeError(f"expected CosmosWMTransformer, got {type(transformer)}")
        if not hasattr(transformer, "action_proj_in"):
            raise TypeError("the Cosmos3 checkpoint has no action modality")
        transformer.requires_grad_(False).eval()
        contracts = load_protocols(config.checkpoint_path)
        tokenizer = self.get_module("text_tokenizer")
        self.runtime = Runtime(
            transformer=transformer,
            vae=self.get_module("vae").requires_grad_(False).eval(),
            tokenizer=tokenizer,
            protocols=MappingProxyType(
                {
                    key: Protocol(
                        contract,
                        make_conditioner(contract, config.checkpoint_path, tokenizer),
                    )
                    for key, contract in contracts.items()
                }
            ),
        )

    def create_pipeline_stages(self, server_args: ServerArgs) -> None:
        config: CosmosWMSGLangConfig = server_args.pipeline_config
        timed = bool(config.stage_timings)
        runtime = self.runtime
        self.add_stage(
            CosmosRequestStage(runtime, record_timings=timed), "cosmos_wm_request"
        )
        self.add_stage(
            CosmosConditionEncodeStage(runtime, record_timings=timed),
            "cosmos_wm_vae_encode",
        )
        self.add_stage(
            CosmosTextEncodingStage(runtime, record_timings=timed),
            "cosmos_wm_text_encoding",
        )
        self.add_stage(
            CosmosDenoiseStage(
                runtime, self.get_module("scheduler"), record_timings=timed
            ),
            "cosmos_wm_denoising",
        )
        self.add_stage(
            CosmosDecodeStage(runtime, record_timings=timed), "cosmos_wm_vae_decode"
        )
        self.add_stage(
            CosmosOutputStage(runtime, record_timings=timed), "cosmos_wm_output"
        )
        if config.warmup:
            summary = self.warm_up(server_args)
            logger.info("Cosmos WM warm-up: %s", json.dumps(summary))

    def execute_group(
        self, batches: Sequence[Req], server_args: ServerArgs
    ) -> list[Any]:
        """Run one group through SGLang's executor, as a GPU worker does.

        The worker's entry point (``forward_batch``) runs a group of one with
        ``forward`` and larger groups with ``run_grouped_requests``, inside the
        executor's request scope.
        """
        return list(self.forward_batch(list(batches), server_args))

    def warm_up(self, server_args: ServerArgs, *, num_inference_steps: int = 2) -> dict:
        """Run every group size ``1..warmup_group_size`` once (allocator and kernel warm-up)."""
        config: CosmosWMSGLangConfig = server_args.pipeline_config
        size = int(config.warmup_group_size or server_args.batching_max_size or 1)
        for key, protocol in self.runtime.protocols.items():
            for count in range(1, size + 1):
                requests = []
                for index in range(count):
                    branch = warmup_branch(
                        protocol.contract,
                        seed=index,
                        state=protocol.conditioner.warmup_state(),
                        contract_id=key,
                    )
                    requests.append(
                        make_request(
                            server_args,
                            branch,
                            request_signature(
                                branch, num_inference_steps=num_inference_steps
                            ),
                            request_id=f"cosmos-warmup-{key}-{count}-{index}",
                            warmup=True,
                        )
                    )
                self.execute_group(requests, server_args)
        return {"groups": size * len(self.runtime.protocols)}


def make_request(
    server_args: Any,
    branch: CosmosBranch,
    signature: Mapping[str, Any],
    *,
    request_id: str,
    warmup: bool = False,
) -> Req:
    """One prepared request carrying ``branch``, as the engine builds it."""
    from sglang.multimodal_gen.runtime.entrypoints.utils import prepare_request

    sampling = CosmosWMSamplingParams(
        request_id=request_id, prompt=branch.task, seed=branch.seed, **signature
    )
    sampling._adjust(server_args)
    request = prepare_request(server_args, sampling)
    request.extra[INPUT_KEY] = branch.wire_inputs()
    if warmup:
        request.is_warmup = True
    return request


def register() -> None:
    """Register the Cosmos DiT with ``ModelRegistry`` and the pipeline."""
    from sglang.multimodal_gen.registry import register_pipeline
    from sglang.multimodal_gen.runtime.models.registry import ModelRegistry

    ModelRegistry.register_model(DIT_CLASS_NAME, DIT_ENTRY)
    register_pipeline(
        CosmosWMPipeline,
        sampling_param_cls=CosmosWMSamplingParams,
        pipeline_config_cls=CosmosWMSGLangConfig,
        overwrite=True,
    )


__all__ = [
    "CosmosWMPipeline",
    "CosmosWMSGLangConfig",
    "CosmosWMSamplingParams",
    "load_contract",
    "make_request",
    "register",
]
