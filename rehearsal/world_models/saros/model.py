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

from __future__ import annotations

import time
from typing import Any

import torch

from rehearsal.core.world_model import (
    BaseWorldModel,
    WorldModelRolloutRequest,
)
from rehearsal.core.world_model_io import (
    ROLLOUT_CHUNK_INDEX,
    WorldModelContext,
    WorldModelEnvOutput,
    WorldModelPrediction,
    advance_contexts,
)
from rehearsal.world_models.saros.adapter import build_saros_adapter
from rehearsal.world_models.saros.contract import validate_wan_sampling_config
from rehearsal.world_models.saros.data import (
    context_to_rollout_state,
    normalize_rollout_robot_state,
    saros_cameras,
)

WAN_DEFAULT_STATE_KEYS = ("states", "state")


def _stack_rollout_states(states: list[dict[str, Any]]) -> dict[str, Any]:
    if not states:
        return {}
    keys = set()
    for state in states:
        keys.update(state.keys())
    stacked: dict[str, Any] = {}
    for key in keys:
        values = [state.get(key) for state in states]
        first = next((value for value in values if value is not None), None)
        if first is None or any(value is None for value in values):
            stacked[key] = values
        elif isinstance(first, torch.Tensor):
            if key == "state":
                normalized_values = [
                    normalize_rollout_robot_state(value) for value in values
                ]
                if all(value is not None for value in normalized_values):
                    values = normalized_values
            stacked[key] = torch.stack(
                [value.detach().cpu() for value in values],
                dim=0,
            ).contiguous()
        elif isinstance(first, dict):
            stacked[key] = _stack_rollout_states(values)
        else:
            stacked[key] = values
    return stacked


class WanWorldModel(BaseWorldModel):
    """Wan dynamics model exposed through the REHEARSAL ``BaseWorldModel`` API.

    Args:
        cfg: The world-model runtime config.
        rollout_bridge: Testing hook replacing the bridge built from ``cfg``.
        engine: The worker's borrowed SGLang client. A standalone bridge
            starts its own.
    """

    def __init__(self, cfg, *, rollout_bridge: Any = None, engine: Any = None) -> None:
        super().__init__()
        from rehearsal.world_models.saros.bridge import SarosRolloutBridge
        from rehearsal.world_models.saros.contract import validate_saros_config

        self.cfg = cfg
        self.seed = cfg["seed"]
        validate_wan_sampling_config(
            num_inference_steps=cfg["num_inference_steps"],
            sigma_shift=cfg["sigma_shift"],
            seed=self.seed,
        )
        self.state_keys = WAN_DEFAULT_STATE_KEYS
        self.condition_frame_length = int(cfg["condition_length"])
        self.chunk = int(cfg["target_length"])
        self.num_frames = self.condition_frame_length + self.chunk
        sidecar = validate_saros_config(
            cfg, condition_length=self.condition_frame_length, target_length=self.chunk
        )
        # Saros selects and resizes its own views from the named cameras.
        self.cameras = saros_cameras(cfg["view_metadata"])
        self.image_size = tuple(int(x) for x in cfg["image_size"])
        self.adapter = build_saros_adapter(cfg, sidecar)
        self.rollout_bridge = (
            SarosRolloutBridge(
                cfg, adapter=self.adapter, sidecar=sidecar, engine=engine
            )
            if rollout_bridge is None
            else rollout_bridge
        )

    @property
    def wan_module(self) -> torch.nn.Module:
        return self.rollout_bridge

    def _rollout_device(self) -> torch.device:
        for tensors in (self.parameters(), self.buffers()):
            for tensor in tensors:
                if tensor.device.type == "cuda":
                    return tensor.device
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return torch.device("cpu")

    def reload(self) -> dict[str, float]:
        return self.rollout_bridge.reload(device=self._rollout_device())

    def offload(self) -> dict[str, float]:
        return self.rollout_bridge.offload()

    def close(self) -> None:
        self.rollout_bridge.close()

    def rollout(self, request: WorldModelRolloutRequest) -> WorldModelEnvOutput:
        return self._rollout_step(
            request.contexts,
            request.actions,
            history_actions=request.history_actions,
            policy_actions=request.policy_actions,
        )

    @staticmethod
    def _rollout_chunk_index(context: WorldModelContext) -> int:
        """Read the branch-local counter independently of the offline anchor."""
        return context.metadata.get(ROLLOUT_CHUNK_INDEX, 0)

    def _rollout_step(
        self,
        contexts: list[WorldModelContext],
        actions: torch.Tensor,
        *,
        history_actions: list[torch.Tensor],
        policy_actions: torch.Tensor,
    ) -> WorldModelEnvOutput:
        started = time.perf_counter()
        actions = torch.as_tensor(actions).detach().cpu().float()
        rollout_states = []
        for context, history in zip(contexts, history_actions, strict=True):
            rollout_state = context_to_rollout_state(
                context,
                cameras=self.cameras,
                image_size=self.image_size,
                state_keys=self.state_keys,
            )
            # A branch's noise depends only on its chunk, not on its batch.
            seed = self.seed + self._rollout_chunk_index(context)
            validate_wan_sampling_config(seed=seed)
            rollout_state["wan_rollout_seed"] = seed
            # Native history states and embodiment history actions for the branch.
            self.adapter.prepare_history(context, rollout_state, history)
            # Contexts retain only real past observations. Pad the temporary
            # frame tensors before batching so frame-0 and full-C contexts can
            # coexist, and mark the invented predecessor transitions invalid.
            history_frames = rollout_state.get("history_frames")
            if isinstance(history_frames, torch.Tensor):
                real_count = min(
                    int(history_frames.shape[0]), self.condition_frame_length
                )
                pad_count = self.condition_frame_length - real_count
                history_frames = history_frames[-self.condition_frame_length :]
                if pad_count:
                    history_frames = torch.cat(
                        [
                            history_frames[:1].expand(
                                pad_count, *history_frames.shape[1:]
                            ),
                            history_frames,
                        ],
                        dim=0,
                    )
                rollout_state["history_frames"] = history_frames.contiguous()
                rollout_state["history_action_valid_mask"] = (
                    torch.arange(max(self.condition_frame_length - 1, 0)) >= pad_count
                )
            history_actions = rollout_state.get("history_actions")
            if isinstance(history_actions, torch.Tensor):
                history_count = max(self.condition_frame_length - 1, 0)
                history_actions = (
                    history_actions[-history_count:]
                    if history_count
                    else history_actions[:0]
                )
                missing = history_count - int(history_actions.shape[0])
                if missing:
                    history_actions = torch.cat(
                        [
                            history_actions.new_zeros(
                                missing, *history_actions.shape[1:]
                            ),
                            history_actions,
                        ],
                        dim=0,
                    )
                rollout_state["history_actions"] = history_actions.contiguous()
            # Pad native states like frames: repeat the first, mark it invalid.
            history_states = rollout_state["history_states"][
                -self.condition_frame_length :
            ]
            missing = self.condition_frame_length - len(history_states)
            rollout_state["history_states"] = torch.cat(
                (history_states[:1].expand(missing, -1), history_states)
            ).contiguous()
            rollout_state["history_state_valid_mask"] = (
                torch.arange(self.condition_frame_length) >= missing
            )
            rollout_states.append(rollout_state)
        states = _stack_rollout_states(rollout_states)

        embodiment_actions = self.adapter.adapt_actions(contexts, actions)
        prepared = time.perf_counter()
        generated = self.rollout_bridge.rollout_step(
            states=states, actions=embodiment_actions
        )
        engine_done = time.perf_counter()
        output = self._postprocess_rollout_output(
            generated,
            contexts=contexts,
            actions=embodiment_actions,
            policy_actions=torch.as_tensor(policy_actions).detach().cpu(),
        )
        # Where the step's time went: request assembly, the SGLang engine
        # (generation, decoding, frame transfer) and the adapter's decoding of
        # predicted states (for example RoboDojo's IK).
        output.metadata["timing"] = {
            "prepare_time": prepared - started,
            "engine_time": engine_done - prepared,
            "postprocess_time": time.perf_counter() - engine_done,
        }
        return output

    def _postprocess_rollout_output(
        self,
        output: WorldModelPrediction,
        *,
        contexts: list[WorldModelContext],
        actions: torch.Tensor,
        policy_actions: torch.Tensor,
    ) -> WorldModelEnvOutput:
        # Only top-level keys are replaced; frames are shared, not copied.
        observations = [dict(observation) for observation in output.observations]
        decoded = self.adapter.decode_observations(observations, contexts)
        next_contexts = advance_contexts(
            contexts, policy_actions, observations, self.condition_frame_length
        )
        width = int(actions.shape[1])
        truncations = output.truncations
        if decoded.truncations is not None and bool(decoded.truncations.any()):
            # Branches the embodiment cannot follow end with this chunk.
            ends = torch.zeros(len(contexts), width, dtype=torch.bool)
            ends[:, -1] = decoded.truncations.bool()
            if truncations is not None:
                ends = ends | torch.as_tensor(
                    truncations
                ).detach().cpu().bool().reshape(len(contexts), -1)
            truncations = ends
        metadata = dict(output.metadata)
        if decoded.stats:
            metadata["stats"] = {**metadata.get("stats", {}), **decoded.stats}
        metadata.setdefault("chunk_width", width)
        metadata.setdefault(
            "prediction_type",
            "dense" if len(observations) > 1 else "boundary",
        )
        return WorldModelEnvOutput(
            observations=observations,
            rewards=output.rewards,
            terminations=output.terminations,
            truncations=truncations,
            next_contexts=next_contexts,
            metadata=metadata,
        )
