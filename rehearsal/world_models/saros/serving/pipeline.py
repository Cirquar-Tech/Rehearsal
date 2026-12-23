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

"""Saros as an SGLang Diffusion 0.5.22 pipeline on SGLang's own components.

SGLang's component loaders load every model from the model directory the
engine writes (:mod:`~rehearsal.world_models.saros.serving.manifest`): the Saros DiT
(:class:`~rehearsal.world_models.saros.serving.dit.SarosWanTransformer3DModel`, resolved
through ``ModelRegistry`` from its ``_class_name`` and given the portable
checkpoint as its weights), SGLang's ``AutoencoderKLWan`` and
``UMT5EncoderModel``, the UMT5 tokenizer and SGLang's
``FlowMatchEulerDiscreteScheduler``. The pipeline is six stages
(:mod:`~rehearsal.world_models.saros.serving.stages`).

Each SGLang request is one world-model branch of one chunk. The scheduler
groups requests whose sampling signature matches (embodiment, views, canvas,
condition/action/prediction lengths, steps, sigma shift, state/reference
presence) and the stages run each group as one batch. Per-request inputs
travel in ``Req.extra["saros"]``; every request returns one
``(frames, states, state_timestamps, info)`` tuple.

Saros is neither a diffusers model nor one of SGLang's task types, so the
configuration overrides three SGLang 0.5.22 defaults that otherwise break it:

* ``supports_dynamic_batching`` is True (the base allows only T2I/T2V);
* ``supports_batching_image_conditioning`` is True (the scheduler's default
  check reads ``req.image_path``, which Saros requests do not set, and the
  worker then dies without a reply);
* ``estimate_request_cost`` returns one per branch (the base reads a VAE
  configuration from the request).

"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
from sglang.multimodal_gen.configs.models.dits.base import DiTConfig
from sglang.multimodal_gen.configs.models.encoders.base import (
    BaseEncoderOutput,
    EncoderConfig,
    TextEncoderArchConfig,
)
from sglang.multimodal_gen.configs.models.encoders.t5 import T5ArchConfig, T5Config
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

from ..models.wan_video_text_encoder import basic_clean, whitespace_clean
from ..pipelines.world_model import SarosPipeline
from ..world_model import SAROS_CONFIG_FILENAME
from . import layouts
from .contract import (
    INPUT_KEY,
    PIPELINE_NAME,
    SarosBranch,
    SarosServingShape,
    canonical_views_json,
    request_signature,
    warmup_branch,
)
from .dit import SAROS_TO_SGLANG_PARAM_NAMES, SarosWanVideoConfig
from .manifest import SAROS_DIT_CLASS_NAME, SAROS_DIT_ENTRY
from .runtime import SarosServingRuntime
from .stages import (
    SarosConditionEncodeStage,
    SarosDecodeStage,
    SarosDenoiseStage,
    SarosOutputStage,
    SarosRequestStage,
    SarosTextEncodingStage,
)

logger = init_logger(__name__)


def saros_prompt_clean(text: str) -> str:
    """Saros' prompt normalization (``HuggingfaceTokenizer(clean="whitespace")``)."""
    return whitespace_clean(basic_clean(text))


def last_hidden_state(outputs: BaseEncoderOutput, text_inputs: Any) -> torch.Tensor:
    """Keep UMT5's padded output; the text stage removes padding by sequence length."""
    return outputs.last_hidden_state


@dataclass
class SarosUMT5ArchConfig(T5ArchConfig):
    """UMT5 tokenized as Saros tokenizes prompts: truncated, padded only to the longest."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.tokenizer_kwargs = {**self.tokenizer_kwargs, "padding": "longest"}


@dataclass
class SarosUMT5Config(T5Config):
    """SGLang UMT5 encoder configuration of the Saros pipeline."""

    arch_config: TextEncoderArchConfig = field(default_factory=SarosUMT5ArchConfig)


@dataclass
class SarosSamplingParams(ActionSamplingParams):
    """Saros request parameters; every field but ``prompt``/``seed`` groups.

    ``prompt`` is the branch's task text and ``seed`` its diffusion seed. The
    arrays travel in ``Req.extra["saros"]`` (:func:`make_request`).
    """

    num_inference_steps: int = 50
    sigma_shift: float = 5.0
    embodiment: str = ""
    views_json: str = "[]"
    height: int = 1
    width: int = 1
    condition_frames: int = 1
    action_frames: int = 1
    prediction_frames: int = 1
    has_states: bool = False
    has_reference: bool = False

    def _set_output_file_name(self) -> None:
        if self.output_file_name is None:
            self.output_file_name = "saros_rollout"
        super()._set_output_file_name()


@dataclass
class SarosSGLangConfig(PipelineConfig):
    """Server-wide Saros settings; ``model_path`` is the engine's model directory.

    Attributes:
        checkpoint_path: The portable ``model.safetensors`` linked as the
            ``transformer`` weights; its sidecar is beside it.
        compile_blocks: ``torch.compile`` the DiT blocks; requires at least one
            warm-up shape.
        warmup_shapes: :class:`SarosServingShape` dictionaries run for every
            group size ``1..batching_max_size`` and text bucket at startup.
        performance: VAE micro-batch sizes
            (VAE micro-batch sizes).
        stage_timings: Synchronize around every stage and return the stage
            durations in each reply's info.
    """

    task_type: ModelTaskType = ModelTaskType.VLA_ACTION
    should_use_guidance: bool = False
    enable_autocast: bool = False
    dit_config: DiTConfig = field(default_factory=SarosWanVideoConfig)
    dit_precision: str = "bf16"
    vae_config: VAEConfig = field(default_factory=WanVAEConfig)
    vae_precision: str = "bf16"
    vae_decode_precision: str = "bf16"
    vae_tiling: bool = False
    vae_sp: bool = False
    text_encoder_configs: tuple[EncoderConfig, ...] = field(
        default_factory=lambda: (SarosUMT5Config(),)
    )
    text_encoder_precisions: tuple[str, ...] = field(default_factory=lambda: ("bf16",))
    preprocess_text_funcs: tuple[Callable[[str], str] | None, ...] = field(
        default_factory=lambda: (saros_prompt_clean,)
    )
    postprocess_text_funcs: tuple[Callable[..., torch.Tensor], ...] = field(
        default_factory=lambda: (last_hidden_state,)
    )
    checkpoint_path: str = ""
    compile_blocks: bool = True
    warmup_shapes: list = field(default_factory=list)
    performance: dict = field(default_factory=dict)
    stage_timings: bool = False

    def __post_init__(self) -> None:
        self.vae_config.load_encoder = True
        self.vae_config.load_decoder = True

    def saros_warmup_shapes(self) -> list[SarosServingShape]:
        """Return the parsed warm-up shapes."""
        return [
            item
            if isinstance(item, SarosServingShape)
            else SarosServingShape.from_dict(item)
            for item in self.warmup_shapes
        ]

    def validate_saros(self) -> None:
        """Validate the Saros-specific fields.

        Raises:
            ValueError: A field is missing or the options are inconsistent.
        """
        if not isinstance(self.checkpoint_path, str) or not self.checkpoint_path:
            raise ValueError("pipeline_config.checkpoint_path must be set")
        for name in ("compile_blocks", "stage_timings"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"pipeline_config.{name} must be a bool")
        if self.compile_blocks and not self.saros_warmup_shapes():
            raise ValueError(
                "compile_blocks requires warmup_shapes so that compilation never happens "
                "while serving; declare the served shapes or disable compile_blocks"
            )
        if not isinstance(self.performance, dict):
            raise ValueError("pipeline_config.performance must be a dict")

    def validate_server_args(self, server_args: Any) -> None:
        """Reject server settings Saros does not support."""
        self.validate_saros()
        if server_args.enable_torch_compile:
            raise ValueError("Saros compiles its own blocks; use compile_blocks")
        if server_args.batching_mode != "dynamic":
            raise ValueError("Saros serving requires batching_mode='dynamic'")
        if server_args.num_gpus != (server_args.dp_size or 1):
            raise ValueError(
                "Saros serving runs one replica per GPU: num_gpus must equal dp_size"
            )

    def supports_dynamic_batching(self) -> bool:
        return True

    def supports_native_grouped_requests(self) -> bool:
        return True

    def supports_batching_image_conditioning(self) -> bool:
        # Condition frames travel per request in Req.extra, never image_path.
        return True

    def estimate_request_cost(self, batch: Any) -> float:
        # Every request is one branch of its group's shape: count branches.
        return 1.0


def checkpoint_tensor_names(
    checkpoint: str | Path,
) -> dict[str, tuple[str, tuple[int, ...]]]:
    """``{name: (dtype, shape)}`` of a safetensors file, read from its header."""
    with open(checkpoint, "rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        header = json.loads(stream.read(size))
    header.pop("__metadata__", None)
    return {
        name: (entry["dtype"], tuple(entry["shape"])) for name, entry in header.items()
    }


def check_checkpoint_mapping(model: torch.nn.Module, checkpoint: str | Path) -> None:
    """Require every checkpoint tensor to name exactly one model parameter, shape for shape.

    SGLang's loader skips unmatched checkpoint tensors with a warning; a
    portable Saros checkpoint must load completely, so the names are checked
    against the model's before serving.

    Raises:
        ValueError: A tensor maps to no parameter, two tensors map to one, a
            shape differs, or a parameter has no tensor.
    """
    from sglang.multimodal_gen.runtime.loader.utils import get_param_names_mapping

    parameters = dict(model.named_parameters())
    mapping = get_param_names_mapping(
        SAROS_TO_SGLANG_PARAM_NAMES, valid_target_names=set(model.state_dict())
    )
    seen: dict[str, str] = {}
    problems = []
    for name, (_, shape) in checkpoint_tensor_names(checkpoint).items():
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
            "the checkpoint does not map onto the Saros SGLang DiT: "
            + "; ".join(problems[:8])
        )


class SarosWorldModelPipeline(ComposedPipelineBase):
    """Frozen Saros inference on SGLang's DiT, VAE, UMT5 and scheduler."""

    pipeline_name = PIPELINE_NAME
    pipeline_config_cls = SarosSGLangConfig
    sampling_params_cls = SarosSamplingParams
    _required_config_modules: list[str] = [
        "transformer",
        "vae",
        "text_encoder",
        "tokenizer",
        "scheduler",
    ]

    def initialize_pipeline(self, server_args: ServerArgs) -> None:
        config: SarosSGLangConfig = server_args.pipeline_config
        config.validate_saros()
        checkpoint = Path(config.checkpoint_path).expanduser().resolve(strict=True)
        world = SarosPipeline._load_world_config(
            checkpoint.parent / SAROS_CONFIG_FILENAME
        )
        transformer = self.get_module("transformer")
        check_checkpoint_mapping(transformer, checkpoint)
        transformer.requires_grad_(False).eval()
        device = next(transformer.parameters()).device
        self.runtime = SarosServingRuntime(
            world,
            transformer=transformer,
            vae=self.get_module("vae").requires_grad_(False).eval(),
            device=device,
            performance=config.performance,
        )
        self.get_module("text_encoder").requires_grad_(False).eval()
        if config.compile_blocks:
            warmed = max(1, len(config.saros_warmup_shapes())) * max(
                1, int(server_args.batching_max_size)
            )
            transformer.compile_blocks(
                recompile_limit=layouts.recompile_budget(
                    warmed, int(world.text.max_length)
                )
            )

    def create_pipeline_stages(self, server_args: ServerArgs) -> None:
        timed = bool(server_args.pipeline_config.stage_timings)
        runtime = self.runtime
        self.add_stage(
            SarosRequestStage(runtime, record_timings=timed), "saros_request"
        )
        self.add_stage(
            SarosConditionEncodeStage(runtime, record_timings=timed), "saros_vae_encode"
        )
        self.add_stage(
            SarosTextEncodingStage(
                runtime,
                self.get_module("text_encoder"),
                self.get_module("tokenizer"),
                record_timings=timed,
            ),
            "saros_text_encoding",
        )
        self.add_stage(
            SarosDenoiseStage(
                runtime, self.get_module("scheduler"), record_timings=timed
            ),
            "saros_denoising",
        )
        self.add_stage(
            SarosDecodeStage(runtime, record_timings=timed), "saros_vae_decode"
        )
        self.add_stage(SarosOutputStage(runtime, record_timings=timed), "saros_output")
        summary = self.warm_up(server_args)
        if summary["groups"]:
            logger.info(
                "Saros pipeline warmed up: %s", json.dumps(summary, sort_keys=True)
            )

    # ------------------------------------------------------------------ groups
    def execute_group(
        self, batches: Sequence[Req], server_args: ServerArgs
    ) -> list[Any]:
        """Run one group through SGLang's executor, as a GPU worker does.

        The worker's entry point (``forward_batch``) runs a group of one with
        ``forward`` and larger groups with ``run_grouped_requests``, inside the
        executor's request scope (component residency, conditioning cache).
        """
        return list(self.forward_batch(list(batches), server_args))

    def warm_up(
        self, server_args: ServerArgs, *, num_inference_steps: int = 2
    ) -> dict[str, Any]:
        """Run every warm-up shape for every group size ``1..batching_max_size`` and text bucket.

        Compiled blocks specialize on the visual layout (shape and group size)
        and the text bucket. Each group runs once with the empty warm-up task,
        the shortest text a request can have, and, with compiled blocks, once
        more forced into every larger bucket, so serving these shapes never
        compiles. Eager blocks run each group once (kernel selection, memory).

        Returns:
            ``{"groups": runs, "text_buckets": buckets, "compiled_graphs": graphs
            compiled meanwhile}``.
        """
        config: SarosSGLangConfig = server_args.pipeline_config
        shapes = config.saros_warmup_shapes()
        dit = self.runtime.transformer
        buckets = dit.compiled_text_buckets()
        world = self.runtime.world_model_config
        registry = world.embodiments
        max_group = max(1, int(server_args.batching_max_size))
        before = compiled_graph_count()
        runs = 0
        warmed: set[int] = set()
        for shape in shapes:
            embodiment = registry.get(registry.resolve(shape.embodiment))
            views = (
                [camera.to_dict() for camera in embodiment.visual.cameras]
                if shape.views is None
                else [dict(view) for view in shape.views]
            )
            views_json = canonical_views_json(views)

            def group(size: int) -> list[Req]:
                requests = []
                for index in range(size):
                    branch = warmup_branch(
                        embodiment, shape, joint_state=world.joint_state, seed=index
                    )
                    signature = request_signature(
                        branch,
                        embodiment=shape.embodiment,
                        views_json=views_json,
                        prediction_frames=shape.prediction_frames,
                        num_inference_steps=num_inference_steps,
                        sigma_shift=5.0,
                    )
                    requests.append(
                        make_request(
                            server_args,
                            branch,
                            signature,
                            request_id=f"saros-warmup-{size}-{index}",
                            warmup=True,
                        )
                    )
                return requests

            for size in range(1, max_group + 1):
                self.execute_group(group(size), server_args)
                runs += 1
                smallest = dit.last_text_bucket()
                for bucket in buckets:
                    if bucket is None or smallest is None or bucket <= smallest:
                        continue
                    with dit.forced_text_bucket(bucket):
                        self.execute_group(group(size), server_args)
                    runs += 1
                if smallest is not None:
                    warmed.update(
                        bucket
                        for bucket in buckets
                        if bucket is not None and bucket >= smallest
                    )
        return {
            "groups": runs,
            "text_buckets": sorted(warmed),
            "compiled_graphs": compiled_graph_count() - before,
        }


def make_request(
    server_args: Any,
    branch: SarosBranch,
    signature: Mapping[str, Any],
    *,
    request_id: str,
    warmup: bool = False,
) -> Req:
    """One prepared request carrying ``branch``, as the engine builds it."""
    from sglang.multimodal_gen.runtime.entrypoints.utils import prepare_request

    sampling = SarosSamplingParams(
        request_id=request_id, prompt=branch.task, seed=branch.seed, **signature
    )
    sampling._adjust(server_args)
    request = prepare_request(server_args, sampling)
    request.extra[INPUT_KEY] = branch.wire_inputs()
    if warmup:
        request.is_warmup = True
    return request


def register() -> None:
    """Register the Saros DiT with ``ModelRegistry`` and the Saros pipeline."""
    from sglang.multimodal_gen.registry import register_pipeline
    from sglang.multimodal_gen.runtime.models.registry import ModelRegistry

    ModelRegistry.register_model(SAROS_DIT_CLASS_NAME, SAROS_DIT_ENTRY)
    register_pipeline(
        SarosWorldModelPipeline,
        sampling_param_cls=SarosSamplingParams,
        pipeline_config_cls=SarosSGLangConfig,
        overwrite=True,
    )


__all__ = [
    "SarosSGLangConfig",
    "SarosSamplingParams",
    "SarosWorldModelPipeline",
    "check_checkpoint_mapping",
    "make_request",
    "register",
]
