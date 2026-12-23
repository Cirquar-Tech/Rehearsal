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

"""The pi0.5 actor: rollout sampling and training log-probabilities.

:class:`Pi05Policy` is OpenPI's pi0.5 (:class:`PI0PytorchCompat`) with what
reinforcement learning needs on top:

- sampling (:meth:`Pi05Policy.predict_action_batch`): the prefix (images and
  instruction) is encoded once into a KV cache, then the action expert
  denoises a chunk in ``num_steps`` flow steps (:mod:`rehearsal.policies.openpi.flow`).
  In ``train`` mode, one randomly drawn flow-SDE step supplies the chunk's
  log-probability. Evaluation uses deterministic ODE steps. The returned
  ``forward_inputs`` keep the denoising chain.
- the training forward (:meth:`Pi05Policy.forward`) recomputes the log-density
  of the stored next sample at the same step under the current weights.

Both run under bf16 autocast over FP32 parameters with the attention kernels
of a fresh process (:meth:`Pi05Policy._numerics`), so the rollout copy and
the trained policy compute alike. Observations go through OpenPI's own
input transforms one row at a time, as in SFT.

One checkpoint serves every embodiment. Each row uses its own robot's
cameras and transforms, and its chunk log-probability covers only that
robot's selected action channels.
Stored rollout inputs share one layout, padded to the widest embodiment, so
rows of every embodiment stack into one training batch.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
from openpi.models import model as openpi_model
from openpi.models.pi0_config import Pi0Config
from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks
from openpi_client import image_tools
from torch.utils._pytree import tree_map

from rehearsal.core.observation import EMBODIMENTS, camera_images, scatter, select_rows
from rehearsal.core.policy import BasePolicy
from rehearsal.policies.modules.attention import use_default_sdpa_kernels
from rehearsal.policies.openpi import flow
from rehearsal.policies.openpi.pi0_compat import PI0PytorchCompat

#: The prompt slot of a stored training input: its tokens are stored instead.
PROMPT_PLACEHOLDER = "xxxx"


@dataclass(frozen=True, kw_only=True)
class Pi05PolicyConfig(Pi0Config):
    """OpenPI's pi0.5 model config plus the reinforcement-learning settings.

    Attributes:
        config_name: The OpenPI training config (``rehearsal/policies/openpi/dataconfig``).
        cameras: OpenPI input key -> observation camera name, in input order.
        image_resolution: ``(height, width)`` every camera is resize-padded to.
        noise_level: Flow-SDE noise of the stochastic rollout step.
        noise_method: Training sampler (``flow_sde`` for PPO and GRPO).
        action_chunk: Actions executed per chunk (of the ``action_horizon``).
        action_env_dim: Leading action channels contributing to log-probabilities.
        num_steps: Denoising steps per chunk.
        train_expert_only: Freeze the VLM; only the action expert trains.
        ignore_last: Never make the final step the stochastic one.
    """

    config_name: str
    cameras: dict
    image_resolution: tuple
    noise_level: float
    noise_method: str
    action_chunk: int
    action_env_dim: int
    num_steps: int
    train_expert_only: bool
    ignore_last: bool


@dataclass(frozen=True)
class PolicyEmbodiment:
    """One embodiment as the shared pi0.5 reads it.

    Attributes:
        cameras: OpenPI input key -> observation camera name, in input order.
        action_dim: Width of each decoded action, including channels outside the loss.
        action_env_dim: Leading channels contributing to log-probabilities.
        inputs: Its OpenPI input transforms (raw row -> model row), composed.
        outputs: Its output transforms (model actions -> its actions), composed.
    """

    cameras: Mapping[str, str]
    action_dim: int
    action_env_dim: int
    inputs: Callable[[dict[str, Any]], dict[str, Any]]
    outputs: Callable[[dict[str, Any]], dict[str, Any]]


def _numpy(value: Any) -> Any:
    return np.asarray(value.detach().cpu()) if torch.is_tensor(value) else value


def _batched(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return tree_map(lambda *items: torch.from_numpy(np.asarray(items).copy()), *rows)


def _pad_width(tensor: torch.Tensor, width: int) -> torch.Tensor:
    """``tensor`` zero-padded on its last axis to ``width`` values."""
    return torch.nn.functional.pad(tensor, (0, width - int(tensor.shape[-1])))


_InputGroups = dict[str, tuple[torch.Tensor, dict[str, Any]]]


@dataclass(frozen=True)
class PreparedObservation:
    """One CPU batch in input order, with raw camera inputs for rollout storage."""

    batch: dict[str, Any]
    groups: _InputGroups
    index: torch.Tensor


@dataclass(frozen=True)
class OpenPIInputs:
    """Prepare a batch of observations using only the CPU input transforms."""

    config: Pi05PolicyConfig
    embodiments: dict[str, PolicyEmbodiment]

    def __call__(self, env_obs: dict[str, Any]) -> PreparedObservation:
        names = list(self.embodiments)
        index = torch.tensor([names.index(name) for name in env_obs[EMBODIMENTS]])
        groups = {}
        parts = []
        for position, (name, embodiment) in enumerate(self.embodiments.items()):
            rows = torch.nonzero(index == position).squeeze(1)
            if rows.numel():
                own = self._camera_inputs(
                    select_rows(env_obs, rows), embodiment.cameras
                )
                groups[name] = (rows, own)
                parts.append((rows, self._model_inputs(own, embodiment)))
        return PreparedObservation(
            scatter(parts, len(index)), groups=groups, index=index
        )

    def _camera_inputs(
        self, env_obs: dict[str, Any], cameras: Mapping[str, str]
    ) -> dict[str, Any]:
        """Prepare the robot's instruction, state and resize-padded camera images."""
        height, width = self.config.image_resolution
        inputs = {
            "prompt": env_obs["task_descriptions"],
            "observation/state": env_obs["states"],
        }
        for key, image in zip(cameras, camera_images(env_obs, cameras.values())):
            array = torch.as_tensor(image).detach().cpu().numpy()
            inputs[key] = torch.from_numpy(
                image_tools.resize_with_pad(array, height, width).copy()
            )
        return inputs

    def _model_inputs(
        self, inputs: dict[str, Any], embodiment: PolicyEmbodiment
    ) -> dict[str, Any]:
        """Transform the same configured camera keys and state on rollout and replay.

        Rollout inputs carry the instruction (``prompt``). Stored inputs
        carry its tokens, which replace a placeholder prompt's tokens.
        """
        rollout = "prompt" in inputs
        arrays = {
            key: inputs[key] for key in ("observation/state", *embodiment.cameras)
        }
        arrays = tree_map(_numpy, arrays)
        count = next(v.shape[0] for v in arrays.values() if hasattr(v, "shape"))
        rows = []
        for index in range(count):
            row = tree_map(lambda value: value[index], arrays)
            row["prompt"] = inputs["prompt"][index] if rollout else PROMPT_PLACEHOLDER
            rows.append(embodiment.inputs(row))
        batch = _batched(rows)
        if not rollout:
            batch["tokenized_prompt"] = inputs["tokenized_prompt"]
            batch["tokenized_prompt_mask"] = inputs["tokenized_prompt_mask"]
        return batch

    def from_stored(self, forward_inputs: dict[str, Any]) -> Any:
        """Transform each robot's saved rows on the CPU and restore batch order."""
        index = forward_inputs["embodiment"].cpu()
        widths = forward_inputs["state_width"].cpu()
        groups = []
        for position, embodiment in enumerate(self.embodiments.values()):
            rows = torch.nonzero(index == position).squeeze(1)
            if not rows.numel():
                continue
            own = {
                key: select_rows(forward_inputs[key], rows)
                for key in (*embodiment.cameras, "tokenized_prompt")
            }
            own["tokenized_prompt_mask"] = select_rows(
                forward_inputs["tokenized_prompt_mask"], rows
            )
            own["observation/state"] = select_rows(
                forward_inputs["observation/state"], rows
            )[:, : int(widths[rows[0]])]
            groups.append((rows, self._model_inputs(own, embodiment)))
        return openpi_model.Observation.from_dict(scatter(groups, len(index)))


class Pi05Policy(PI0PytorchCompat, BasePolicy):
    """pi0.5 with flow-SDE action sampling and log-probability recomputation."""

    config: Pi05PolicyConfig
    prepare_observation: OpenPIInputs

    def __init__(self, config: Pi05PolicyConfig):
        super().__init__(config)
        self._rollout_rng = flow.RolloutRNG(torch.initial_seed())

    def set_embodiments(self, embodiments: Mapping[str, PolicyEmbodiment]) -> None:
        """Store camera inputs in one layout, with embodiments indexed by name."""
        ordered = dict(sorted(embodiments.items()))
        self.prepare_observation = OpenPIInputs(self.config, embodiments=ordered)
        self._stored_action_dim = max(item.action_dim for item in ordered.values())
        self._stored_cameras = tuple(
            dict.fromkeys(
                key for embodiment in ordered.values() for key in embodiment.cameras
            )
        )

    @contextlib.contextmanager
    def _numerics(self) -> Iterator[None]:
        """bf16 autocast over the FP32 parameters, and the attention kernels a
        fresh process picks (:func:`use_default_sdpa_kernels`), for sampling
        and the training forward alike, whatever else the process imported."""
        device = next(self.parameters()).device
        use_default_sdpa_kernels(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            yield

    def _environment_actions(
        self, actions: torch.Tensor, state: torch.Tensor, transform: Callable
    ) -> torch.Tensor:
        """Apply the robot's output transform row by row and trim to ``action_chunk``."""
        rows = [
            transform(
                tree_map(
                    lambda value: np.asarray(value[index].detach().cpu()),
                    {"actions": actions, "state": state},
                )
            )
            for index in range(actions.shape[0])
        ]
        return _batched(rows)["actions"][:, : self.config.action_chunk]

    # ----- the model -----

    def _prefix(self, images, image_masks, tokens, token_masks):
        """Build the prefix mask and KV cache once per action chunk."""
        embeddings, pad_masks, att_masks = self.embed_prefix(
            images, image_masks, tokens, token_masks
        )
        positions = torch.cumsum(pad_masks, dim=1) - 1
        _, cache = self.paligemma_with_expert.forward(
            attention_mask=self._prepare_attention_masks_4d(
                make_att_2d_masks(pad_masks, att_masks)
            ),
            position_ids=positions,
            past_key_values=None,
            inputs_embeds=[embeddings, None],
            use_cache=True,
        )
        return pad_masks, cache

    def _velocity(self, state, x_t, time, prefix_mask, cache) -> torch.Tensor:
        """The action expert's velocity for ``x_t`` at ``time`` (``[B]``)."""
        embeddings, pad_masks, att_masks, adarms = self.embed_suffix(state, x_t, time)
        rows, prefix_length = prefix_mask.shape
        to_prefix = prefix_mask[:, None, :].expand(
            rows, pad_masks.shape[1], prefix_length
        )
        masks = torch.cat([to_prefix, make_att_2d_masks(pad_masks, att_masks)], dim=2)
        positions = (
            torch.sum(prefix_mask, dim=-1)[:, None] + torch.cumsum(pad_masks, dim=1) - 1
        )
        outputs, _ = self.paligemma_with_expert.forward(
            attention_mask=self._prepare_attention_masks_4d(masks),
            position_ids=positions,
            past_key_values=cache,
            inputs_embeds=[None, embeddings],
            use_cache=False,
            adarms_cond=[None, adarms],
        )
        suffix = outputs[1][:, -self.config.action_horizon :].to(dtype=torch.float32)
        return self.action_out_proj(suffix)

    def _noise_schedule(self, device, dtype) -> tuple[torch.Tensor, torch.Tensor]:
        times = flow.schedule(self.config.num_steps, device)
        level = torch.tensor(self.config.noise_level, device=device, dtype=dtype)
        return times, flow.sde_sigmas(times, level)

    # ----- rollout -----

    def predict_action_batch(
        self,
        env_obs: dict[str, Any],
        mode: Literal["train", "eval"] = "train",
        compute_values: bool = True,
        *,
        sampling_seeds: list[int] | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Sample actions from raw observations and keep the training inputs."""
        return self.sample_actions(
            self.prepare_observation(env_obs), mode, sampling_seeds=sampling_seeds
        )

    def sample_actions(
        self,
        prepared: PreparedObservation,
        mode: Literal["train", "eval"] = "train",
        *,
        sampling_seeds: list[int] | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Denoise once for the batch, then decode each embodiment's actions."""
        device = next(self.parameters()).device
        # Move a separate tensor tree so the normalized CPU batch stays reusable.
        batch = tree_map(
            lambda x: x.to(device).contiguous() if torch.is_tensor(x) else x,
            prepared.batch,
        )
        observation = openpi_model.Observation.from_dict(batch)
        with self._numerics():
            sampled = self._sample(
                observation, mode=mode, sampling_seeds=sampling_seeds
            )
        count = len(observation.state)
        actions = self._embodiment_actions(
            sampled["actions"], observation.state, prepared.groups
        )
        stored_actions = _pad_width(actions, self._stored_action_dim)
        inputs = self._stored_inputs(prepared.groups, count)
        inputs["embodiment"] = prepared.index
        logprobs = self._chunk_logprobs(sampled["prev_logprobs"], prepared.index)
        return actions, {
            "prev_logprobs": logprobs,
            "prev_values": None,
            "forward_inputs": {
                "chains": sampled["chains"],
                "denoise_inds": sampled["denoise_inds"],
                "tokenized_prompt": batch["tokenized_prompt"],
                "tokenized_prompt_mask": batch["tokenized_prompt_mask"],
                "action": stored_actions.reshape(count, -1).contiguous(),
                "model_action": sampled["actions"].reshape(count, -1).contiguous(),
                **inputs,
            },
        }

    def _embodiment_actions(
        self, actions: torch.Tensor, state: torch.Tensor, groups: _InputGroups
    ) -> torch.Tensor:
        """Each row's actions use its own transform, padded to this batch's widest."""
        parts = []
        for name, (rows, _) in groups.items():
            index = rows.to(actions.device)
            own = self._environment_actions(
                actions[index],
                state[index],
                self.prepare_observation.embodiments[name].outputs,
            )
            parts.append((rows, own))
        width = max(int(own.shape[-1]) for _, own in parts)
        return scatter(
            [(rows, _pad_width(own, width)) for rows, own in parts], len(actions)
        )

    def _stored_inputs(
        self, groups: _InputGroups, count: int
    ) -> dict[str, torch.Tensor]:
        """Pad missing cameras with black images and record each raw state width."""
        parts = []
        for name, (rows, own) in groups.items():
            embodiment = self.prepare_observation.embodiments[name]
            state = torch.as_tensor(own["observation/state"]).detach().cpu()
            black = torch.zeros_like(own[next(iter(embodiment.cameras))])
            parts.append(
                (
                    rows,
                    {
                        **{
                            key: own[key] if key in own else black
                            for key in self._stored_cameras
                        },
                        "observation/state": _pad_width(state, self.config.action_dim),
                        "state_width": torch.full(
                            (int(rows.numel()),), int(state.shape[-1])
                        ),
                    },
                )
            )
        return scatter(parts, count)

    def _chunk_logprobs(
        self, logprobs: torch.Tensor, index: torch.Tensor
    ) -> torch.Tensor:
        """Sum float32 log-probabilities over each robot's selected action channels."""
        index = index.to(logprobs.device)
        sums = torch.zeros(len(index), dtype=torch.float32, device=logprobs.device)
        for position, embodiment in enumerate(
            self.prepare_observation.embodiments.values()
        ):
            rows = torch.nonzero(index == position).squeeze(1)
            if rows.numel():
                own = logprobs[rows][..., : embodiment.action_env_dim]
                sums = sums.index_put(
                    (rows,), own.float().reshape(rows.numel(), -1).sum(dim=-1)
                )
        return sums

    @torch.no_grad()
    def _sample(
        self, observation, *, mode: str, sampling_seeds: list[int] | None = None
    ) -> dict:
        rows = observation.state.shape[0]
        device = observation.state.device
        steps = self.config.num_steps
        shape = (rows, self.config.action_horizon, self.config.action_dim)
        if mode == "train":
            step_rng, noise = self._rollout_rng.for_batch(
                shape, device, sampling_seeds, draws=steps + 1
            )
            stochastic = flow.sde_step(
                steps, ignore_last=self.config.ignore_last, generator=step_rng
            )
        else:
            # Simulator evaluation owns and restores the episode's torch streams.
            noise = (self.sample_noise(shape, device) for _ in range(steps + 1))
            stochastic = -1
        x_t = next(noise)
        images, image_masks, tokens, token_masks, state = self._preprocess_observation(
            observation, train=False
        )
        prefix_mask, cache = self._prefix(images, image_masks, tokens, token_masks)
        times, sigmas = self._noise_schedule(device, x_t.dtype)
        chains, logprobs = [x_t], []
        for step in range(steps):
            index = torch.tensor(step, device=device).expand(rows)
            velocity = self._velocity(state, x_t, times[index], prefix_mask, cache)
            mean, std = flow.transition(
                x_t, velocity, times, index, sigmas if step == stochastic else None
            )
            x_t = mean + next(noise) * std
            chains.append(x_t)
            logprobs.append(flow.gaussian_logprob(x_t, mean, std))
        denoise_inds = torch.full(
            (rows, steps), stochastic, dtype=torch.long, device=device
        )
        logprobs = torch.stack(logprobs, dim=1)[
            :, :, : self.config.action_chunk, : self.config.action_env_dim
        ]
        return {
            "actions": x_t,
            "chains": torch.stack(chains, dim=1),
            # Eval mode reads the last (deterministic, zero) step.
            "prev_logprobs": logprobs[torch.arange(rows), denoise_inds[:, 0]],
            "denoise_inds": denoise_inds,
        }

    # ----- training -----

    def forward(
        self,
        forward_inputs: dict[str, Any],
        compute_values: bool = False,
    ) -> dict[str, Any]:
        """Re-evaluate the stored chains under the current actor weights."""
        with self._numerics():
            return {"logprobs": self._logprobs(forward_inputs)}

    def _logprobs(self, forward_inputs: dict[str, Any]) -> torch.Tensor:
        chains = forward_inputs["chains"]
        device = chains.device
        index = forward_inputs["denoise_inds"].to(device=device)[:, 0]
        observation = self.prepare_observation.from_stored(forward_inputs)
        images, image_masks, tokens, token_masks, state = self._preprocess_observation(
            observation, train=False
        )
        prefix_mask, cache = self._prefix(
            [image.to(device) for image in images],
            [mask.to(device) for mask in image_masks],
            tokens.to(device),
            token_masks.to(device),
        )
        state = state.to(device)
        rows = torch.arange(state.shape[0], device=device)
        x_t, x_next = chains[rows, index], chains[rows, index + 1]
        times, sigmas = self._noise_schedule(device, x_t.dtype)
        velocity = self._velocity(state, x_t, times[index], prefix_mask, cache)
        mean, std = flow.transition(x_t, velocity, times, index, sigmas)
        logprobs = flow.gaussian_logprob(x_next, mean, std)[
            :, : self.config.action_chunk, : self.config.action_env_dim
        ]
        return self._chunk_logprobs(logprobs, forward_inputs["embodiment"])

    # ----- training setup -----

    def freeze_vlm(self) -> None:
        """Freeze the VLM (SigLIP and Gemma) when only the expert trains."""
        if self.config.train_expert_only:
            self.paligemma_with_expert.paligemma.eval()
            for parameter in self.paligemma_with_expert.paligemma.parameters():
                parameter.requires_grad = False
