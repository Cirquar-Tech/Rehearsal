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

"""GigaWorld as an SGLang Diffusion 0.5.22 pipeline on SGLang's own components.

SGLang's component loaders load every model from the model directory the
engine writes (:mod:`~rehearsal.world_models.gigaworld.serving.manifest`): the GigaWorld DiT
(:class:`~rehearsal.world_models.gigaworld.serving.dit.GigaWorldHeliosTransformer`, SGLang's
Helios transformer resolved through ``ModelRegistry`` and given the portable
checkpoint as its weights), SGLang's ``AutoencoderKLWan`` and
``UMT5EncoderModel`` with the UMT5 tokenizer, and SGLang's
``FlowUniPCMultistepScheduler``. The pipeline is six stages
(:mod:`~rehearsal.world_models.gigaworld.serving.stages`).

Each SGLang request is one branch of one chunk. The scheduler groups requests
whose sampling signature matches (embodiment, views, resolution, chunk length,
steps); task text, seed, states, memory and history stay per request.
Per-request arrays travel in ``Req.extra["gigaworld_wm"]``; every request
returns one ``(frames, states, memory, info)`` tuple.

GigaWorld is neither a diffusers pipeline nor one of SGLang's task types, so,
as for Saros, the configuration overrides three SGLang defaults that otherwise
break it: dynamic batching is allowed, image conditioning is declared batchable
(inputs never use ``image_path``) and every request costs one branch.

"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
from sglang.multimodal_gen.configs.models.dits.base import DiTConfig
from sglang.multimodal_gen.configs.models.encoders.base import EncoderConfig
from sglang.multimodal_gen.configs.models.vaes.base import VAEConfig
from sglang.multimodal_gen.configs.models.vaes.wanvae import WanVAEConfig
from sglang.multimodal_gen.configs.pipeline_configs.base import (
    ModelTaskType,
    PipelineConfig,
)
from sglang.multimodal_gen.configs.sample.action import ActionSamplingParams
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

from rehearsal.serving.sglang.diffusion.execution import compiled_graph_count

from ..config import GIGAWORLD_CONFIG_FILENAME, MODEL_FILENAME, GigaWorldConfig
from .codec import (
    GigaWorldUMT5Config,
    SGLangVideoCodec,
    clean_prompt,
    masked_hidden_state,
)
from .contract import (
    DEFAULT_NUM_INFERENCE_STEPS,
    INPUT_KEY,
    PIPELINE_NAME,
    GigaWorldBranch,
    request_signature,
    warmup_branch,
)
from .dit import GigaWorldHeliosConfig
from .execution import compile_blocks
from .manifest import DIT_CLASS_NAME, DIT_ENTRY, checkpoint_directory
from .runtime import GigaWorldServingRuntime
from .stages import (
    GigaWorldConditionEncodeStage,
    GigaWorldDecodeStage,
    GigaWorldDenoiseStage,
    GigaWorldOutputStage,
    GigaWorldRequestStage,
    GigaWorldTextEncodingStage,
)

logger = init_logger(__name__)


@dataclass
class GigaWorldSGLangConfig(PipelineConfig):
    """Server-wide settings; ``model_path`` is the engine's model directory.

    Attributes:
        checkpoint_path: The portable checkpoint directory (``model.safetensors``
            and ``gigaworld_config.json``).
        compile_blocks: ``torch.compile`` the transformer blocks; every group
            size of every embodiment is compiled at startup.
        warmup: Run every group size once at startup (always on with
            ``compile_blocks``).
        warmup_group_size: Largest warmed group; ``0`` uses ``batching_max_size``.
        stage_timings: Synchronize around every stage and return the stage
            durations in each reply's info.
    """

    task_type: ModelTaskType = ModelTaskType.VLA_ACTION
    should_use_guidance: bool = False
    enable_autocast: bool = False
    # SGLang must not move modules between stages.
    supports_auto_residency: bool = False
    dit_config: DiTConfig = field(default_factory=GigaWorldHeliosConfig)
    dit_precision: str = "bf16"
    vae_config: VAEConfig = field(default_factory=WanVAEConfig)
    vae_precision: str = "bf16"
    vae_decode_precision: str = "bf16"
    vae_tiling: bool = False
    vae_sp: bool = False
    text_encoder_configs: tuple[EncoderConfig, ...] = field(
        default_factory=lambda: (GigaWorldUMT5Config(),)
    )
    # SGLang's UMT5 in BF16 strays from FP32 by up to 30% on some prompts (GigaWorld's
    # BF16 encoder by at most ~11%); in FP32 it equals the FP32 reference exactly.
    text_encoder_precisions: tuple[str, ...] = field(default_factory=lambda: ("fp32",))
    preprocess_text_funcs: tuple[Callable[[str], str] | None, ...] = field(
        default_factory=lambda: (clean_prompt,)
    )
    postprocess_text_funcs: tuple[Callable[..., torch.Tensor], ...] = field(
        default_factory=lambda: (masked_hidden_state,)
    )
    checkpoint_path: str = ""
    compile_blocks: bool = False
    warmup: bool = True
    warmup_group_size: int = 0
    stage_timings: bool = False

    def __post_init__(self) -> None:
        self.vae_config.load_encoder = True
        self.vae_config.load_decoder = True

    def validate_gigaworld(self) -> None:
        """Validate the GigaWorld-specific fields.

        Raises:
            ValueError: A field is missing or invalid.
        """
        if not isinstance(self.checkpoint_path, str) or not self.checkpoint_path:
            raise ValueError("pipeline_config.checkpoint_path must be set")
        for name in ("compile_blocks", "warmup", "stage_timings"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"pipeline_config.{name} must be a bool")
        size = self.warmup_group_size
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError(
                "pipeline_config.warmup_group_size must be a non-negative integer"
            )

    def validate_server_args(self, server_args: Any) -> None:
        """Reject server settings the grouped stages do not support."""
        self.validate_gigaworld()
        if server_args.enable_torch_compile:
            raise ValueError("GigaWorld compiles its own blocks; use compile_blocks")
        if server_args.batching_mode != "dynamic":
            raise ValueError("GigaWorld serving requires batching_mode='dynamic'")
        if server_args.num_gpus != (server_args.dp_size or 1):
            raise ValueError(
                "GigaWorld serving runs one replica per GPU: num_gpus == dp_size"
            )

    def supports_dynamic_batching(self) -> bool:
        # The base config allows dynamic batching only for T2I/T2V task types.
        return True

    def supports_native_grouped_requests(self) -> bool:
        return True

    def supports_batching_image_conditioning(self) -> bool:
        # Frames travel per request in Req.extra, never image_path; the default
        # check reads the absent image_path and kills the worker.
        return True

    def estimate_request_cost(self, batch: Any) -> float:
        # Every request is one branch of its group's shape.
        return 1.0

    def supports_action_endpoint(self) -> bool:
        return False


@dataclass
class GigaWorldSamplingParams(ActionSamplingParams):
    """Request parameters; every field but ``prompt``/``seed`` groups requests.

    ``prompt`` is the branch's task text and ``seed`` its noise seed; the arrays
    travel in ``Req.extra["gigaworld_wm"]`` (:func:`make_request`).
    """

    num_inference_steps: int = DEFAULT_NUM_INFERENCE_STEPS
    embodiment: str = ""
    views: int = 1
    height: int = 1
    width: int = 1
    prediction_frames: int = 1

    def _set_output_file_name(self) -> None:
        if self.output_file_name is None:
            self.output_file_name = "gigaworld_wm_rollout"
        super()._set_output_file_name()


def checkpoint_tensor_shapes(checkpoint: str | Path) -> dict[str, tuple[int, ...]]:
    """``{name: shape}`` of a safetensors file, read from its header."""
    with open(checkpoint, "rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        header = json.loads(stream.read(size))
    header.pop("__metadata__", None)
    return {name: tuple(entry["shape"]) for name, entry in header.items()}


def check_checkpoint_mapping(model: torch.nn.Module, checkpoint: str | Path) -> None:
    """Require every checkpoint tensor to name exactly one model parameter, shape for shape.

    SGLang's loader skips unmatched checkpoint tensors with a warning, which
    would silently drop, for example, the state stream; a portable GigaWorld
    checkpoint must load completely.

    Raises:
        ValueError: A tensor maps to no parameter, two tensors map to one, a
            shape differs, or a parameter has no tensor.
    """
    from sglang.multimodal_gen.runtime.loader.utils import get_param_names_mapping

    parameters = dict(model.named_parameters())
    mapping = get_param_names_mapping(
        model.param_names_mapping, valid_target_names=set(model.state_dict())
    )
    seen: dict[str, str] = {}
    problems = []
    for name, shape in checkpoint_tensor_shapes(checkpoint).items():
        target = mapping(name)[0]
        parameter = parameters.get(target)
        if parameter is None:
            problems.append(f"{name} -> {target}: no such parameter")
        elif target in seen:
            problems.append(f"{name} and {seen[target]} both map to {target}")
        elif tuple(parameter.shape) != shape:
            problems.append(
                f"{name}: checkpoint {shape} vs parameter {tuple(parameter.shape)}"
            )
        seen.setdefault(target, name)
    missing = sorted(set(parameters) - set(seen))
    if missing:
        problems.append(f"parameters without a checkpoint tensor: {missing[:8]}")
    if problems:
        raise ValueError(
            "the checkpoint does not map onto the GigaWorld SGLang DiT: "
            + "; ".join(problems[:8])
        )


class GigaWorldWMPipeline(ComposedPipelineBase):
    """Frozen GigaWorld prediction on SGLang's DiT, VAE, UMT5 and scheduler."""

    pipeline_name = PIPELINE_NAME
    pipeline_config_cls = GigaWorldSGLangConfig
    sampling_params_cls = GigaWorldSamplingParams
    _required_config_modules: list[str] = [
        "transformer",
        "vae",
        "text_encoder",
        "tokenizer",
        "scheduler",
    ]

    def initialize_pipeline(self, server_args: ServerArgs) -> None:
        from .dit import GigaWorldHeliosTransformer

        config: GigaWorldSGLangConfig = server_args.pipeline_config
        config.validate_gigaworld()
        directory = checkpoint_directory(config.checkpoint_path)
        world = GigaWorldConfig.load(directory / GIGAWORLD_CONFIG_FILENAME)
        transformer = self.get_module("transformer")
        if not isinstance(transformer, GigaWorldHeliosTransformer):
            raise TypeError(
                f"expected GigaWorldHeliosTransformer, got {type(transformer)}"
            )
        check_checkpoint_mapping(transformer, directory / MODEL_FILENAME)
        transformer.requires_grad_(False).eval()
        vae = self.get_module("vae").requires_grad_(False).eval()
        self.runtime = GigaWorldServingRuntime(
            world, transformer=transformer, vae=SGLangVideoCodec(vae)
        )
        self.get_module("text_encoder").requires_grad_(False).eval()
        if config.compile_blocks:
            compile_blocks(
                transformer, self._warmup_group_size(server_args) * len(world.controls)
            )

    @staticmethod
    def _warmup_group_size(server_args: ServerArgs) -> int:
        config: GigaWorldSGLangConfig = server_args.pipeline_config
        return int(config.warmup_group_size or server_args.batching_max_size or 1)

    def create_pipeline_stages(self, server_args: ServerArgs) -> None:
        config: GigaWorldSGLangConfig = server_args.pipeline_config
        timed = bool(config.stage_timings)
        runtime = self.runtime
        self.add_stage(
            GigaWorldRequestStage(runtime, record_timings=timed), "gigaworld_request"
        )
        self.add_stage(
            GigaWorldConditionEncodeStage(runtime, record_timings=timed),
            "gigaworld_vae_encode",
        )
        self.add_stage(
            GigaWorldTextEncodingStage(
                runtime,
                self.get_module("text_encoder"),
                self.get_module("tokenizer"),
                record_timings=timed,
            ),
            "gigaworld_text_encoding",
        )
        self.add_stage(
            GigaWorldDenoiseStage(
                runtime, self.get_module("scheduler"), record_timings=timed
            ),
            "gigaworld_denoising",
        )
        self.add_stage(
            GigaWorldDecodeStage(runtime, record_timings=timed), "gigaworld_vae_decode"
        )
        self.add_stage(
            GigaWorldOutputStage(runtime, record_timings=timed), "gigaworld_output"
        )
        if config.warmup or config.compile_blocks:
            summary = self.warm_up(server_args)
            logger.info("GigaWorld warm-up: %s", json.dumps(summary, sort_keys=True))

    def execute_group(
        self, batches: Sequence[Req], server_args: ServerArgs
    ) -> list[Any]:
        """Run one group through SGLang's executor, as a GPU worker does.

        The worker's entry point (``forward_batch``) runs a group of one with
        ``forward`` and larger groups with ``run_grouped_requests``, inside the
        executor's request scope.
        """
        return list(self.forward_batch(list(batches), server_args))

    def warm_up(
        self, server_args: ServerArgs, *, num_inference_steps: int = 2
    ) -> dict[str, Any]:
        """Run every group size ``1..warmup_group_size`` of every embodiment once.

        With compiled blocks this compiles every graph serving can need before
        any request arrives: a served shape varies only with the embodiment and
        the group size (task texts are padded to one length, memory and states
        to fixed shapes). Runs under ``torch.inference_mode`` as serving does,
        so warm-up and serving share their graphs.

        Returns:
            ``{"groups": runs, "compiled_graphs": graphs compiled meanwhile}``.
        """
        world = self.runtime.config
        size = self._warmup_group_size(server_args)
        before = compiled_graph_count()
        runs = 0
        with torch.inference_mode():
            for index in sorted(world.controls):
                name = world.embodiments.get(index).name
                for count in range(1, size + 1):
                    requests = []
                    for seed in range(count):
                        branch = warmup_branch(world, name, seed=seed)
                        signature = request_signature(
                            branch,
                            embodiment=name,
                            num_inference_steps=num_inference_steps,
                        )
                        requests.append(
                            make_request(
                                server_args,
                                branch,
                                signature,
                                request_id=f"gigaworld-warmup-{name}-{count}-{seed}",
                                warmup=True,
                            )
                        )
                    self.execute_group(requests, server_args)
                    runs += 1
        return {"groups": runs, "compiled_graphs": compiled_graph_count() - before}


def make_request(
    server_args: Any,
    branch: GigaWorldBranch,
    signature: Mapping[str, Any],
    *,
    request_id: str,
    warmup: bool = False,
) -> Req:
    """One prepared request carrying ``branch``, as the engine builds it."""
    from sglang.multimodal_gen.runtime.entrypoints.utils import prepare_request

    sampling = GigaWorldSamplingParams(
        request_id=request_id, prompt=branch.task, seed=branch.seed, **signature
    )
    sampling._adjust(server_args)
    request = prepare_request(server_args, sampling)
    request.extra[INPUT_KEY] = branch.wire_inputs()
    if warmup:
        request.is_warmup = True
    return request


def register() -> None:
    """Register the GigaWorld DiT with ``ModelRegistry`` and the pipeline."""
    from sglang.multimodal_gen.registry import register_pipeline
    from sglang.multimodal_gen.runtime.models.registry import ModelRegistry

    ModelRegistry.register_model(DIT_CLASS_NAME, DIT_ENTRY)
    register_pipeline(
        GigaWorldWMPipeline,
        sampling_param_cls=GigaWorldSamplingParams,
        pipeline_config_cls=GigaWorldSGLangConfig,
        overwrite=True,
    )


__all__ = [
    "GigaWorldSGLangConfig",
    "GigaWorldSamplingParams",
    "GigaWorldWMPipeline",
    "check_checkpoint_mapping",
    "make_request",
    "register",
]
