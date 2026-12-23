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

"""One scheduler group goes through request preparation, VAE and text encoding, denoising and decoding."""

from __future__ import annotations

from typing import Any, Optional

import torch
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.text_encoding import (
    TextEncodingStage,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs

from rehearsal.serving.sglang.diffusion.execution import (
    GroupMember,
)
from rehearsal.serving.sglang.diffusion.flow import (
    FlowStream,
    sample,
    stream_schedulers,
    uniform_sigmas,
)
from rehearsal.serving.sglang.diffusion.group import GroupStage, GroupState

from ..pipelines._world_model.forward import saros_forward
from ..utils.data.text_cache import format_state_prompt, format_view_prompt
from .contract import INPUT_KEY
from .execution import group_request, rollout_outputs
from .runtime import SarosServingRuntime


class _SarosStage(GroupStage):
    def __init__(
        self, runtime: SarosServingRuntime, *, record_timings: bool = False
    ) -> None:
        super().__init__()
        self.runtime = runtime
        self.record_timings = record_timings


class SarosRequestStage(_SarosStage):
    """Validate the grouped window and encode its camera geometry."""

    creates_group = True

    def forward_group(
        self, state: GroupState, batches: list[Req], server_args: ServerArgs
    ) -> Optional[list[Any]]:
        members = [
            GroupMember(batch.request_id, batch.sampling_params, batch.extra[INPUT_KEY])
            for batch in batches
        ]
        params = members[0].params
        if int(params.action_frames) != int(params.condition_frames) - 1 + int(
            params.prediction_frames
        ):
            raise ValueError(
                "Saros serving predicts one chunk per request: actions must cover "
                "the C-1 history transitions and P future frames"
            )
        runtime = self.runtime
        prepared = runtime.prepare_request(group_request(members))
        shape = prepared.condition_images.shape
        state["members"] = members
        state["prepared"] = prepared
        state["view_embeddings"] = runtime.encode_view_geometry(
            prepared.views, image_height=int(shape[-3]), image_width=int(shape[-2])
        )
        return None


class SarosConditionEncodeStage(_SarosStage):
    """Encode every view's condition frames with SGLang's VAE (``encode_video``).

    Writes ``condition_latents`` ``[B, V, 48, Lc, H/16, W/16]``.
    """

    def forward_group(
        self, state: GroupState, batches: list[Req], server_args: ServerArgs
    ) -> Optional[list[Any]]:
        prepared = state["prepared"]
        latents = self.runtime.encode_video(prepared.condition_images)
        if int(latents.shape[3]) != prepared.temporal.condition_latents:
            raise RuntimeError(
                "VAE condition latent length differs from the temporal contract: "
                f"{latents.shape[3]} != {prepared.temporal.condition_latents}."
            )
        state["condition_latents"] = latents
        return None


class SarosTextEncodingStage(GroupStage, TextEncodingStage):
    """Encode the per-view and state prompts with SGLang's tokenizer and UMT5.

    The prompts are Saros' (``format_view_prompt``/``format_state_prompt``,
    the state prompt stored verbatim in the embodiment). Each distinct prompt
    is encoded once, alone, through ``encode_text``: its embedding does not
    depend on the other prompts of the group and repeats hit SGLang's
    conditioning cache. Padding is removed, as Saros' packed cross-attention
    expects. Writes ``context`` (``[B][V]`` tensors) and ``state_context``
    (``[B]`` tensors, or ``None`` for video-only checkpoints).
    """

    def __init__(
        self,
        runtime: SarosServingRuntime,
        text_encoder: torch.nn.Module,
        tokenizer: Any,
        *,
        record_timings: bool = False,
    ) -> None:
        TextEncodingStage.__init__(self, [text_encoder], [tokenizer])
        self.runtime = runtime
        self.record_timings = record_timings

    def forward_group(
        self, state: GroupState, batches: list[Req], server_args: ServerArgs
    ) -> Optional[list[Any]]:
        runtime = self.runtime
        config = runtime.world_model_config
        text = config.text
        if not text.enabled:
            raise RuntimeError("the active checkpoint has text conditioning disabled")
        prepared = state["prepared"]
        joint = runtime.joint_state_enabled
        registry = config.embodiments
        rows = []
        for sample_index, (task, views) in enumerate(
            zip(prepared.task_texts, prepared.views)
        ):
            description = (
                registry.get(int(prepared.embodiment_ids[sample_index])).state_prompt
                if joint
                else ""
            )
            prompts = [
                format_view_prompt(
                    task,
                    view.description
                    if hasattr(view, "description")
                    else view["description"],
                    description,
                )
                for view in views
            ]
            if joint:
                prompts.append(format_state_prompt(task, description))
            rows.append(prompts)
        embeddings: dict[str, torch.Tensor] = {}
        for prompt in dict.fromkeys(prompt for row in rows for prompt in row):
            embeds, _, _, _, seq_lens = self.encode_text(
                prompt,
                server_args,
                return_attention_mask=True,
                max_length=int(text.max_length),
                device=runtime.device,
            )
            length = int(seq_lens[0][0])
            embedding = embeds[0][0, :length]
            if length < 1 or embedding.shape[-1] != int(text.hidden_dim):
                raise ValueError(
                    f"UMT5 embedding has an incompatible shape {tuple(embedding.shape)}"
                )
            embeddings[prompt] = embedding.to(
                device=runtime.device, dtype=runtime.torch_dtype
            )
        contexts = tuple(tuple(embeddings[prompt] for prompt in row) for row in rows)
        if joint:
            state["context"] = tuple(row[:-1] for row in contexts)
            state["state_context"] = tuple(row[-1] for row in contexts)
        else:
            state["context"] = contexts
            state["state_context"] = None
        return None


class SarosDenoiseStage(_SarosStage):
    """Denoise video latents and native states with the SGLang Saros DiT.

    The initial noise and conditioning come from ``prepare_denoising`` (Saros'
    code, as ``denoise_prepared`` uses it); each modality is a flow stream
    stepped by its own copy of the pipeline's SGLang scheduler on Saros'
    schedule. Writes ``latents`` in ``denoise_prepared``'s return format.
    """

    def __init__(
        self,
        runtime: SarosServingRuntime,
        scheduler: Any,
        *,
        record_timings: bool = False,
    ) -> None:
        super().__init__(runtime, record_timings=record_timings)
        self.scheduler = scheduler

    def forward_group(
        self, state: GroupState, batches: list[Req], server_args: ServerArgs
    ) -> Optional[list[Any]]:
        runtime = self.runtime
        dit = runtime.transformer
        prepared = state["prepared"]
        members = state["members"]
        params = members[0].params
        temporal = prepared.temporal
        steps = int(params.num_inference_steps)
        inputs = runtime.prepare_denoising(
            prepared,
            state["condition_latents"],
            num_inference_steps=steps,
            sigma_shift=float(params.sigma_shift),
            seed=[int(member.params.seed) for member in members],
            rand_device="cpu",
            state_context=state["state_context"],
        )
        device = torch.device(runtime.device)
        action_tokens, _ = dit.prepare_action_condition(
            actions=inputs.actions,
            action_valid_mask=inputs.action_valid_mask,
            embodiment_id=inputs.embodiment_id,
            action_timestamps=inputs.action_timestamps,
            latent_length=temporal.total_latents,
            fps=inputs.fps,
            dtype=runtime.torch_dtype,
            device=device,
        )
        action_kv_cache = dit.prepare_action_kv_cache(action_tokens)
        joint = bool(inputs.joint_kwargs)
        schedulers = stream_schedulers(
            self.scheduler,
            2 if joint else 1,
            shift=float(params.sigma_shift),
            sigmas=uniform_sigmas(steps),
        )
        prefix = inputs.clean_prefix
        condition_latents = temporal.condition_latents

        def restore_video(latents: torch.Tensor) -> torch.Tensor:
            latents[:, :, :, :condition_latents].copy_(prefix)
            return latents

        streams = {"video": FlowStream(inputs.latents, schedulers[0], restore_video)}
        if joint:
            clean_states, state_mask = inputs.clean_states, inputs.state_mask
            condition_frames = temporal.condition_frames

            def restore_states(states: torch.Tensor) -> torch.Tensor:
                states[:, :condition_frames].copy_(clean_states)
                return states.masked_fill_(~state_mask, 0)

            streams["state"] = FlowStream(
                inputs.joint_kwargs["states"], schedulers[1], restore_states
            )
        batch_size = int(inputs.latents.shape[0])
        context, view_embeddings = state["context"], state["view_embeddings"]

        def velocity(index: int, timestep: torch.Tensor, latents: dict) -> dict:
            joint_kwargs = dict(inputs.joint_kwargs)
            if joint:
                joint_kwargs["states"] = latents["state"]
            prediction = saros_forward(
                dit,
                latents=latents["video"],
                timestep=timestep.to(device=device, dtype=runtime.torch_dtype)
                .reshape(1)
                .expand(batch_size),
                actions=inputs.actions,
                action_valid_mask=inputs.action_valid_mask,
                embodiment_id=inputs.embodiment_id,
                action_timestamps=inputs.action_timestamps,
                condition_latent_length=condition_latents,
                fps=inputs.fps,
                action_kv_cache=action_kv_cache,
                context=context,
                view_embeddings=view_embeddings,
                **joint_kwargs,
            )
            if not joint:
                return {"video": _stacked(prediction, latents["video"], "video")}
            if not isinstance(prediction, dict) or set(prediction) != {
                "video",
                "state",
            }:
                raise RuntimeError("joint DiT must return video and state predictions")
            return {
                "video": _stacked(prediction["video"], latents["video"], "video"),
                "state": _stacked(prediction["state"], latents["state"], "state"),
            }

        with dit.rollout_cache():
            final = sample(streams, schedulers[0].timesteps, velocity)
        if joint:
            state["latents"] = {
                "video": final["video"],
                "state": final["state"],
                "embodiment_ids": inputs.state_ids,
                "state_timestamps": inputs.state_times,
            }
        else:
            state["latents"] = final["video"]
        return None


def _stacked(value: Any, like: torch.Tensor, name: str) -> torch.Tensor:
    if isinstance(value, (list, tuple)):
        value = torch.stack(tuple(value), dim=0)
    if not isinstance(value, torch.Tensor) or value.shape != like.shape:
        raise RuntimeError(
            f"DiT {name} prediction must match its latents {tuple(like.shape)}, "
            f"got {getattr(value, 'shape', None)}"
        )
    return value


class SarosDecodeStage(_SarosStage):
    """Decode latents with SGLang's VAE and native states (``decode_prediction_latents``).

    Writes ``prediction`` (the chunk's ``SarosOutput``, tensor output).
    """

    def forward_group(
        self, state: GroupState, batches: list[Req], server_args: ServerArgs
    ) -> Optional[list[Any]]:
        state["prediction"] = self.runtime.decode_prediction_latents(
            state["latents"], state["prepared"].temporal
        )
        return None


class SarosOutputStage(_SarosStage):
    """Quantize decoded frames and split one batched reply into branches."""

    def forward_group(
        self, state: GroupState, batches: list[Req], server_args: ServerArgs
    ) -> Optional[list[Any]]:
        outputs = rollout_outputs(
            state["prediction"],
            state["members"],
            {"stage_seconds": dict(state.timings)},
        )
        # A list output lets the scheduler spill large arrays to shared memory.
        return [
            OutputBatch(output=[output], metrics=batch.metrics)
            for batch, output in zip(batches, outputs)
        ]
