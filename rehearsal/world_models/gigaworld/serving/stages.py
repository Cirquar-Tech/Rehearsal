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

"""The six stages of GigaWorld's SGLang pipeline.

One scheduler group (requests whose sampling signature matched) is one batched
chunk. All stages share
one :class:`~rehearsal.serving.sglang.diffusion.group.GroupState`:

1. :class:`GigaWorldRequestStage` validates the group, prepares the condition
   states (``prepare_chunk``) and renders every branch's control video on the
   host (``render_controls``, threaded per branch);
2. :class:`GigaWorldConditionEncodeStage` builds every branch's memory (the
   memory it carries, its encoded history and first frame, or the empty memory
   of an episode's first frame) and VAE-encodes the control videos and the
   current frames with SGLang's ``AutoencoderKLWan``;
3. :class:`GigaWorldTextEncodingStage` encodes each distinct task with SGLang's
   UMT5 through ``TextEncodingStage.encode_text``, padded to
   ``max_text_tokens`` with zeros after the prompt;
4. :class:`GigaWorldDenoiseStage` denoises the future latents and the future
   state tokens with the SGLang GigaWorld DiT, each stream stepped by its own
   copy of SGLang's ``FlowUniPCMultistepScheduler`` on GigaWorld's released
   sigma grid (:func:`released_sigmas`);
5. :class:`GigaWorldDecodeStage` decodes the window, the states and the
   updated memory (``finish_chunk``);
6. :class:`GigaWorldOutputStage` returns one ``(frames, states, memory, info)``
   per request.

Everything that is not a model computation is GigaWorld's own code, so requests
are validated, conditioned and decoded exactly as ``GigaWorldPipeline`` does it.
"""

from __future__ import annotations

import dataclasses
import functools
import os
from typing import Any

import numpy as np
import torch
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.text_encoding import (
    TextEncodingStage,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs

from rehearsal.serving.sglang.diffusion.execution import (
    GroupMember,
    compiled_graph_count,
    numerics_flags,
)
from rehearsal.serving.sglang.diffusion.flow import (
    FlowStream,
    sample,
    stream_schedulers,
)
from rehearsal.serving.sglang.diffusion.group import GroupStage, GroupState

from ..pipeline import UNIPC_SETTINGS
from .contract import INPUT_KEY, group_mismatches, validate_wire_inputs
from .execution import branch_memory
from .runtime import GigaWorldServingRuntime


@functools.lru_cache(maxsize=16)
def _released_sigmas(num_inference_steps: int) -> tuple[float, ...]:
    from diffusers import UniPCMultistepScheduler

    scheduler = UniPCMultistepScheduler(**UNIPC_SETTINGS)
    scheduler.set_timesteps(int(num_inference_steps))
    return tuple(scheduler.sigmas[:-1].double().tolist())


def released_sigmas(num_inference_steps: int) -> np.ndarray:
    """GigaWorld-1's released UniPC sigmas (flow sigmas, shift 5), without the final zero.

    SGLang's ``FlowUniPCMultistepScheduler`` builds a different grid of its own;
    given these sigmas and no shift, its timesteps and sigmas equal the
    released ``diffusers.UniPCMultistepScheduler``'s exactly.
    """
    return np.asarray(_released_sigmas(int(num_inference_steps)), dtype=np.float64)


class _GigaWorldStage(GroupStage):
    def __init__(
        self, runtime: GigaWorldServingRuntime, *, record_timings: bool = False
    ) -> None:
        super().__init__()
        self.runtime = runtime
        self.record_timings = record_timings


class GigaWorldRequestStage(_GigaWorldStage):
    """Validate the group, prepare its condition states and render its control videos.

    Writes ``members``, ``request`` (the :class:`~rehearsal.world_models.gigaworld.pipeline.ChunkRequest`,
    its memory a meta-device placeholder until the next stage) and
    ``control_video``.
    """

    creates_group = True

    def forward_group(
        self, state: GroupState, batches: list[Req], server_args: ServerArgs
    ) -> list[Any] | None:
        members = [
            GroupMember(batch.request_id, batch.sampling_params, batch.extra[INPUT_KEY])
            for batch in batches
        ]
        first = members[0].params
        for member in members:
            validate_wire_inputs(member.inputs, member.params)
            mismatched = group_mismatches(member.params, first)
            if mismatched:
                raise ValueError(f"grouped GigaWorld requests disagree on {mismatched}")
        runtime = self.runtime
        inputs = [member.inputs for member in members]
        placeholder = torch.empty(
            len(members),
            runtime.vae.channels,
            1 + runtime.layout.history,
            *runtime.latent_size(first.embodiment),
            device="meta",
        )
        request = runtime.prepare_chunk(
            embodiment=first.embodiment,
            frames=torch.from_numpy(np.stack([item["frames"] for item in inputs])),
            states=[torch.from_numpy(item["states"]) for item in inputs],
            actions=torch.from_numpy(np.stack([item["actions"] for item in inputs])),
            tasks=[member.params.prompt for member in members],
            memory=placeholder,
            seeds=[int(member.params.seed) for member in members],
            num_inference_steps=int(first.num_inference_steps),
            references=(
                torch.from_numpy(np.stack([item["reference"] for item in inputs]))
                if all("reference" in item for item in inputs)
                else None
            ),
        )
        state["members"] = members
        state["request"] = request
        state["control_video"] = runtime.render_controls(request)
        return None


class GigaWorldConditionEncodeStage(_GigaWorldStage):
    """Build every branch's memory, then encode the control videos and current frames.

    Writes ``request`` (with its memory), ``controls`` and ``current``.
    """

    def forward_group(
        self, state: GroupState, batches: list[Req], server_args: ServerArgs
    ) -> list[Any] | None:
        runtime = self.runtime
        members = state["members"]
        request = state["request"]
        embodiment = members[0].params.embodiment
        memory = torch.cat(
            [branch_memory(runtime, embodiment, member.inputs) for member in members]
        )
        if tuple(memory.shape) != tuple(request.memory.shape):
            raise ValueError(
                f"memory must be {list(request.memory.shape)}, got {list(memory.shape)}"
            )
        request = dataclasses.replace(request, memory=memory)
        controls, current = runtime.encode_chunk(request, state["control_video"])
        state["request"] = request
        state["controls"] = controls
        state["current"] = current
        return None


class GigaWorldTextEncodingStage(GroupStage, TextEncodingStage):
    """Encode each distinct task with SGLang's tokenizer and UMT5, padded with zeros.

    A task is encoded once, alone, through ``encode_text``: its embedding does
    not depend on the other tasks of the group, and repeats hit SGLang's
    conditioning cache. Writes ``text`` (``[B, max_text_tokens, dim]``).
    """

    def __init__(
        self,
        runtime: GigaWorldServingRuntime,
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
    ) -> list[Any] | None:
        runtime = self.runtime
        tokens = int(runtime.config.temporal.max_text_tokens)
        width = int(runtime.config.model.transformer.text_dim)
        tasks = state["request"].tasks
        embeddings: dict[str, torch.Tensor] = {}
        for task in dict.fromkeys(tasks):
            embeds = self.encode_text(
                task,
                server_args,
                return_attention_mask=True,
                max_length=tokens,
                device=runtime.device,
            )[0]
            embedding = embeds[0]
            if tuple(embedding.shape) != (1, tokens, width):
                raise ValueError(
                    f"UMT5 embedding has an incompatible shape {tuple(embedding.shape)}"
                )
            embeddings[task] = embedding[0]
        state["text"] = torch.stack([embeddings[task] for task in tasks])
        return None


class GigaWorldDenoiseStage(_GigaWorldStage):
    """Denoise the future latents and states with the SGLang GigaWorld DiT.

    Args:
        runtime: The replica's runtime.
        scheduler: The pipeline's loaded ``FlowUniPCMultistepScheduler``;
            every group steps private copies of it, one per stream.
        record_timings: Record the stage's duration.

    Writes ``inputs`` (the :class:`~rehearsal.world_models.gigaworld.pipeline.DenoisingInputs`),
    ``sample`` and ``state_sample`` (the final FP32 latents and states).
    """

    def __init__(
        self,
        runtime: GigaWorldServingRuntime,
        scheduler: Any,
        *,
        record_timings: bool = False,
    ) -> None:
        super().__init__(runtime, record_timings=record_timings)
        self.scheduler = scheduler

    def forward_group(
        self, state: GroupState, batches: list[Req], server_args: ServerArgs
    ) -> list[Any] | None:
        runtime = self.runtime
        request = state["request"]
        inputs = runtime.denoising_inputs(
            request,
            controls=state["controls"],
            current=state["current"],
            text=state["text"],
        )
        video_scheduler, state_scheduler = stream_schedulers(
            self.scheduler,
            2,
            shift=1.0,
            sigmas=released_sigmas(request.num_inference_steps),
            device=runtime.device,
        )
        streams = {
            "video": FlowStream(inputs.sample, video_scheduler),
            "state": FlowStream(inputs.state_sample, state_scheduler),
        }

        def velocity(index: int, timestep: torch.Tensor, latents: dict) -> dict:
            with set_forward_context(
                current_timestep=index, attn_metadata=None, forward_batch=batches[0]
            ):
                video, states = runtime.velocity(
                    inputs, latents["video"], latents["state"], timestep
                )
            return {"video": video, "state": states}

        final = sample(streams, video_scheduler.timesteps, velocity)
        state["inputs"] = inputs
        state["sample"] = final["video"]
        state["state_sample"] = final["state"]
        return None


class GigaWorldDecodeStage(_GigaWorldStage):
    """Decode the window and its states, and append the future latents to the memory.

    Writes ``prediction`` (the :class:`~rehearsal.world_models.gigaworld.pipeline.ChunkPrediction`).
    """

    def forward_group(
        self, state: GroupState, batches: list[Req], server_args: ServerArgs
    ) -> list[Any] | None:
        state["prediction"] = self.runtime.finish_chunk(
            state["request"], state["inputs"], state["sample"], state["state_sample"]
        )
        return None


class GigaWorldOutputStage(_GigaWorldStage):
    """Return one ``(frames, states, memory, info)`` per request."""

    def forward_group(
        self, state: GroupState, batches: list[Req], server_args: ServerArgs
    ) -> list[Any] | None:
        prediction = state["prediction"]
        frames = prediction.frames.numpy()
        states = prediction.states.float().numpy()
        memories = prediction.memory.float().cpu().numpy()
        common = {
            "embodiment": state["members"][0].params.embodiment,
            "group_request_ids": [member.request_id for member in state["members"]],
            "numerics": numerics_flags(),
            "compiled_graphs": compiled_graph_count(),
            "worker_pid": os.getpid(),
            "stage_seconds": dict(state.timings),
        }
        # A list output lets the scheduler spill large arrays to shared memory.
        return [
            OutputBatch(
                output=[
                    (
                        frames[index],
                        states[index],
                        memories[index],
                        {**common, "group_index": index},
                    )
                ],
                metrics=batch.metrics,
            )
            for index, batch in enumerate(batches)
        ]
