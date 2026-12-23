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

"""The six stages of the Cosmos3 world model's SGLang pipeline.

One scheduler group (requests whose sampling signature matched) is one batched
rollout, following ``OmniMoTModel.generate_samples_from_batch`` for this
checkpoint. The stages share one
:class:`~rehearsal.serving.sglang.diffusion.group.GroupState`:

1. :class:`CosmosRequestStage` validates the group and builds every branch's
   conditioning with the runtime's conditioner (:mod:`.conditioners`): caption
   tokens, the clean payload ``[a_1..a_T | s_0..s_T]`` and the current frames
   on the model's canvas;
2. :class:`CosmosConditionEncodeStage` VAE-encodes every view's current frame
   (camera-major latents, frame 0 of each view clean), crops the latents to
   the views' content as the model does after encoding (the conditioner's
   ``latent_size``) and draws each branch's
   initial noise from its seed (vision and payload each from a fresh
   ``RandomState(seed)``; payload padding columns zero);
3. :class:`CosmosTextEncodingStage` runs the UND language model once per
   branch into per-layer text K/V and builds the varlen layout and the GEN
   mRoPE cache;
4. :class:`CosmosDenoiseStage` denoises the vision latents and the payload as
   two streams, each stepped by its own copy of SGLang's
   ``FlowUniPCMultistepScheduler``, with velocities zeroed on clean entries and
   no classifier-free guidance (the RoboCasa rollout uses guidance 1); an odd
   latent side gets one zero row or column for every forward and the velocity
   is cropped back, as ``cosmos_framework``'s ``patchify_and_pack_latents`` does;
5. :class:`CosmosDecodeStage` decodes each view of each branch with SGLang's
   VAE; the conditioner crops the frames to the views' size and decodes the
   states;
6. :class:`CosmosOutputStage` returns one ``(frames, states, info)`` per request.
"""

from __future__ import annotations

import os
from typing import Any

import torch
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.server_args import ServerArgs

from rehearsal.serving.sglang.diffusion.execution import (
    GroupMember,
    numerics_flags,
)
from rehearsal.serving.sglang.diffusion.flow import (
    FlowStream,
    sample,
    stream_schedulers,
)
from rehearsal.serving.sglang.diffusion.group import GroupStage, GroupState

from . import conditioning as cond
from . import layout as lay
from .contract import INPUT_KEY, group_mismatches, validate_shapes, validate_wire_inputs
from .execution import (
    Runtime,
    branch_layout,
    decode_views,
    encode_frames,
)


class _CosmosStage(GroupStage):
    def __init__(self, runtime: Runtime, *, record_timings: bool = False) -> None:
        super().__init__()
        self.runtime = runtime
        self.record_timings = record_timings


class CosmosRequestStage(_CosmosStage):
    """Validate the group and build every branch's conditioning.

    Writes ``members``, ``layout`` (:class:`~.layout.BranchLayout`),
    ``token_ids`` (caption tokens per branch), ``clean_payload`` (float32
    ``[B, 2T+1, max_action_dim]`` on the device) and ``frames`` (each branch's
    uint8 ``[V,H,W,3]`` current frames on the model's canvas).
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
        if first.contract_id not in self.runtime.protocols:
            raise ValueError(f"Unknown Cosmos contract_id {first.contract_id!r}.")
        protocol = self.runtime.protocols[first.contract_id]
        for member in members:
            validate_wire_inputs(member.inputs, member.params)
            mismatched = group_mismatches(member.params, first)
            if mismatched:
                raise ValueError(f"grouped Cosmos requests disagree on {mismatched}")
            validate_shapes(**member.inputs, contract=protocol.contract)
        state["contract_id"] = first.contract_id
        inputs = [
            protocol.conditioner.inputs(member.params.prompt, member.inputs)
            for member in members
        ]
        state["members"] = members
        state["layout"] = branch_layout(
            protocol.contract, protocol.conditioner.latent_size
        )
        state["token_ids"] = [item.token_ids for item in inputs]
        state["clean_payload"] = torch.stack([item.payload for item in inputs]).to(
            self.runtime.device
        )
        state["frames"] = [item.frames for item in inputs]
        return None


class CosmosConditionEncodeStage(_CosmosStage):
    """Encode frame 0 of every view and draw each branch's initial state.

    Writes ``vision`` (float32 ``[B, C, V*T, h, w]``), ``payload`` (float32
    ``[B, 2T+1, max_action_dim]``), ``vision_noisy`` and ``payload_noisy``
    (the frames and payload rows that are generated).
    """

    def forward_group(
        self, state: GroupState, batches: list[Req], server_args: ServerArgs
    ) -> list[Any] | None:
        runtime = self.runtime
        protocol = runtime.protocols[state["contract_id"]]
        device = runtime.device
        members = state["members"]
        layout = state["layout"]
        clean_payload = state["clean_payload"]
        views, frames_per_view = layout.views, layout.latent_frames
        # The model removes the canvas padding from the latent after encoding.
        height, width = protocol.conditioner.latent_size
        first_latents = [
            encode_frames(runtime.vae, frames, device)[..., :height, :width]
            for frames in state["frames"]
        ]
        channels = first_latents[0].shape[1]
        clean_vision = torch.zeros(
            (len(members), channels, views * frames_per_view, height, width),
            device=device,
        )
        for index, latent in enumerate(first_latents):
            clean_vision[index, :, ::frames_per_view] = latent[:, :, 0].transpose(0, 1)
        vision_noisy = lay.vision_noisy_frames(layout).to(device)
        payload_noisy = lay.payload_noisy_rows(layout).to(device)
        v_mask = vision_noisy.float().view(1, 1, -1, 1, 1)
        p_mask = payload_noisy.float().view(1, -1, 1)
        vision_noise = torch.stack(
            [
                cond.seeded_normal((1, *clean_vision.shape[1:]), m.params.seed)[0]
                for m in members
            ]
        ).to(device)
        payload_noise = torch.stack(
            [
                cond.seeded_normal(tuple(clean_payload.shape[1:]), m.params.seed)
                for m in members
            ]
        ).to(device)
        payload = (1.0 - p_mask) * clean_payload + p_mask * payload_noise
        payload[..., cond.raw_payload_dim(protocol.contract) :] = 0
        state["vision"] = (1.0 - v_mask) * clean_vision + v_mask * vision_noise
        state["payload"] = payload
        state["vision_noisy"] = vision_noisy
        state["payload_noisy"] = payload_noisy
        return None


class CosmosTextEncodingStage(_CosmosStage):
    """Run the UND pathway once per branch (text K/V reused by every step).

    Writes ``text`` (:class:`~.dit.TextCache`), ``varlen`` (the group's
    :class:`~.layout.PackedLayout`), ``rope`` (the GEN mRoPE cache) and
    ``domain_ids``.
    """

    def forward_group(
        self, state: GroupState, batches: list[Req], server_args: ServerArgs
    ) -> list[Any] | None:
        runtime = self.runtime
        protocol = runtime.protocols[state["contract_id"]]
        model, device, contract = runtime.transformer, runtime.device, protocol.contract
        layout = state["layout"]
        text = model.encode_text(state["token_ids"])
        positions = torch.stack(
            [
                lay.gen_positions(
                    layout,
                    length,
                    fps=float(contract["fps"]),
                    base_fps=float(contract["base_fps"]),
                    temporal_compression=int(contract["temporal_compression_factor"]),
                    margin=int(contract["temporal_modality_margin"]),
                )
                for length in text.lengths
            ],
            dim=1,
        ).to(device)  # [3,B,N]
        state["text"] = text
        state["varlen"] = lay.packed_layout(text.lengths, layout.gen_tokens, device)
        state["rope"] = model.rope_cache(positions, model.proj_in.weight.dtype)
        state["domain_ids"] = torch.full(
            (len(text.lengths),),
            int(contract["domain_id"]),
            dtype=torch.long,
            device=device,
        )
        return None


class CosmosDenoiseStage(_CosmosStage):
    """Denoise the vision latents and the payload with SGLang's UniPC scheduler.

    Args:
        runtime: The replica's modules.
        scheduler: The pipeline's loaded ``FlowUniPCMultistepScheduler``; every
            group steps private copies of it, one per stream.
        record_timings: Record the stage's duration.

    Writes ``vision`` and ``payload`` (the final float32 latents).
    """

    def __init__(
        self, runtime: Runtime, scheduler: Any, *, record_timings: bool = False
    ) -> None:
        super().__init__(runtime, record_timings=record_timings)
        self.scheduler = scheduler

    def forward_group(
        self, state: GroupState, batches: list[Req], server_args: ServerArgs
    ) -> list[Any] | None:
        runtime = self.runtime
        protocol = runtime.protocols[state["contract_id"]]
        model, device = runtime.transformer, runtime.device
        dtype = model.proj_in.weight.dtype
        first = state["members"][0].params
        batch = len(state["members"])
        vision_noisy, payload_noisy = state["vision_noisy"], state["payload_noisy"]
        v_keep = vision_noisy.to(dtype).view(1, 1, -1, 1, 1)
        p_keep = payload_noisy.to(dtype).view(1, -1, 1)
        raw_dim = cond.raw_payload_dim(protocol.contract)
        height, width = protocol.conditioner.latent_size
        pad = (0, (-width) % lay.PATCH, 0, (-height) % lay.PATCH)
        vision_scheduler, payload_scheduler = stream_schedulers(
            self.scheduler,
            2,
            shift=float(first.sigma_shift),
            num_inference_steps=int(first.num_inference_steps),
            device=device,
        )
        streams = {
            "vision": FlowStream(state["vision"], vision_scheduler),
            "payload": FlowStream(state["payload"], payload_scheduler),
        }

        def velocity(index: int, timestep: torch.Tensor, latents: dict) -> dict:
            video_v, payload_v = model.forward_branches(
                torch.nn.functional.pad(latents["vision"].to(dtype), pad),
                latents["payload"].to(dtype),
                timestep.float().expand(batch),
                text=state["text"],
                rope=state["rope"],
                layout=state["varlen"],
                vision_noisy=vision_noisy,
                payload_noisy=payload_noisy,
                domain_ids=state["domain_ids"],
            )
            video_v = video_v[..., :height, :width]
            payload_v = payload_v * p_keep
            payload_v[..., raw_dim:] = 0
            return {"vision": video_v * v_keep, "payload": payload_v}

        final = sample(streams, vision_scheduler.timesteps, velocity)
        state["vision"], state["payload"] = final["vision"], final["payload"]
        return None


class CosmosDecodeStage(_CosmosStage):
    """Decode every view of every branch and its states.

    Writes ``decoded``: one ``(frames, states)`` per branch, uint8
    ``[V,T+1,H,W,3]`` at the views' size and float64 native ``[T+1,S]`` NumPy
    arrays.
    """

    def forward_group(
        self, state: GroupState, batches: list[Req], server_args: ServerArgs
    ) -> list[Any] | None:
        runtime = self.runtime
        protocol = runtime.protocols[state["contract_id"]]
        contract = protocol.contract
        layout = state["layout"]
        vision, payload = state["vision"], state["payload"]
        channels, _, height, width = vision.shape[1:]
        chunk = layout.action_tokens
        a_dim = int(contract["action_stream_dim"])
        s_dim = int(contract["state_stream_dim"])
        decoded = []
        for index in range(vision.shape[0]):
            per_view = vision[index].reshape(
                channels, layout.views, layout.latent_frames, height, width
            )
            video = decode_views(runtime.vae, per_view.transpose(0, 1).contiguous())
            rows = payload[index, chunk:, a_dim : a_dim + s_dim]
            decoded.append(protocol.conditioner.outputs(video, rows))
        state["decoded"] = decoded
        return None


class CosmosOutputStage(_CosmosStage):
    """Return one ``(frames, states, info)`` per request."""

    def forward_group(
        self, state: GroupState, batches: list[Req], server_args: ServerArgs
    ) -> list[Any] | None:
        common = {
            "contract_id": state["contract_id"],
            "group_request_ids": [member.request_id for member in state["members"]],
            "numerics": numerics_flags(),
            "worker_pid": os.getpid(),
            "stage_seconds": dict(state.timings),
        }
        # A list output lets the scheduler spill large arrays to shared memory.
        return [
            OutputBatch(
                output=[(frames, states, {**common, "group_index": index})],
                metrics=b.metrics,
            )
            for index, (b, (frames, states)) in enumerate(
                zip(batches, state["decoded"])
            )
        ]
