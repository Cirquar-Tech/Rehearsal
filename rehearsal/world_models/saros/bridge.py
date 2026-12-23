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

"""Frozen, explicit-view Saros inference through Saros' SGLang serving engine.

The bridge uses one :class:`rehearsal.world_models.saros.serving.engine.SarosSGLangEngine` on
the worker's GPU. Its SGLang scheduler and GPU worker are child processes of
the world-model env worker; they compile the served shape at startup, sleep
(GPU memory released to pinned CPU memory) outside imagined rollouts, and
exit with the worker. In a run over several embodiments one engine
serves a bridge per embodiment: the engine takes
the embodiment with every call.
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from rehearsal.core.observation import IMAGES
from rehearsal.core.world_model_io import WorldModelPrediction
from rehearsal.serving.sglang.diffusion.launch import (
    DiffusionClient,
    DiffusionModel,
    DiffusionSpec,
)
from rehearsal.world_models.saros.adapter import SarosAdapter, build_saros_adapter
from rehearsal.world_models.saros.contract import (
    resolve_embodiment,
    saros_serving_options,
    validate_saros_config,
)
from rehearsal.world_models.saros.data import saros_cameras

_LOGGER = logging.getLogger(__name__)


def _load_api() -> Any:
    """Load the native Saros serving API.

    Importing it does not import SGLang; the engine does when it starts.
    """
    from rehearsal.world_models.saros import serving

    return serving


def load_saros_engine_class() -> type:
    """Validate the serving imports, including SGLang Diffusion, without a GPU."""
    api = _load_api()
    if importlib.util.find_spec("sglang.multimodal_gen") is None:
        raise ImportError("Saros serving needs SGLang Diffusion (sglang[diffusion]).")
    return api.SarosSGLangEngine


def _tensor(value: Any, dtype: torch.dtype | None = None) -> torch.Tensor:
    """One input on the CPU, in its own numeric convention."""
    result = torch.as_tensor(value).detach().cpu()
    return result if dtype is None else result.to(dtype=dtype)


def _uint8_frames(frames: torch.Tensor) -> torch.Tensor:
    """RGB frames as uint8. Resized context frames arrive as float copies of
    uint8 pixels; the engine takes the exact uint8 values."""
    return frames if frames.dtype == torch.uint8 else frames.round().to(torch.uint8)


def _group_sizes(predictions: list[Any]) -> list[int]:
    """Sizes of the groups the scheduler formed, in first-seen order."""
    groups = Counter(
        tuple(prediction.info["group_request_ids"]) for prediction in predictions
    )
    return list(groups.values())


def saros_serving_spec(
    cfgs: Sequence[Any], *, engine_factory: Any = None
) -> DiffusionSpec:
    """One shared checkpoint and one warmup shape per served embodiment."""
    cfg = cfgs[0]
    serving = saros_serving_options(cfg["serving"])
    api = _load_api()
    return DiffusionSpec.for_model(
        api.SarosSGLangEngine if engine_factory is None else engine_factory,
        str(Path(str(cfg["init_checkpoint"])).expanduser().resolve()),
        api.SarosServingAssets.from_model_config(cfg),
        batch_size=int(cfg["inference_micro_batch_size"]),
        serving=serving,
        compile=serving["compile"],
        warmup_shapes=[
            api.SarosServingShape(
                embodiment=served["domain"],
                condition_frames=int(served["condition_length"]),
                prediction_frames=int(served["target_length"]),
                height=int(served["image_size"][0]),
                width=int(served["image_size"][1]),
                views=tuple(dict(view) for view in served["view_metadata"]),
            )
            for served in cfgs
        ]
        if serving["compile"]
        else [],
    )


class SarosRolloutBridge(DiffusionModel, nn.Module):
    """Adapt REHEARSAL contexts to frozen Saros rollouts served by SGLang.

    Every branch of a rollout step is one request; the scheduler groups up to
    ``inference_micro_batch_size`` of them per DiT batch, and a branch's noise
    depends only on its own seed. Predicted native states stay in the
    selected embodiment's state layout, separate from the policy's states.

    Args:
        cfg: The world-model runtime config.
        adapter: The embodiment's Saros adapter; built from ``cfg`` if omitted.
        sidecar: The validated sidecar; validated from ``cfg`` if omitted.
        engine_factory: Testing hook replacing ``SarosSGLangEngine``.
        engine: Borrow the worker's inference client, possibly shared across embodiments.
            A standalone bridge starts its own engine.
    """

    rollout_method_name = "rollout_step"
    require_predicted_states = True

    def __init__(
        self,
        cfg: Any,
        adapter: SarosAdapter | None = None,
        sidecar: dict[str, Any] | None = None,
        engine_factory: Any = None,
        engine: DiffusionClient | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.condition_length = int(cfg["condition_length"])
        self.target_length = int(cfg["target_length"])
        if sidecar is None:
            sidecar = validate_saros_config(
                cfg,
                condition_length=self.condition_length,
                target_length=self.target_length,
            )
        self.domain = cfg["domain"]
        embodiment = resolve_embodiment(sidecar, self.domain)
        self.adapter = build_saros_adapter(cfg, sidecar) if adapter is None else adapter
        self.action_dim = int(embodiment.action["dim"])
        self.state_dim = int(embodiment.state["dim"])
        self.views = [dict(view) for view in cfg["view_metadata"]]
        if not self.views:
            raise ValueError("Saros requires view_metadata entries.")
        #: Observation camera names, in Saros view order.
        self.cameras = saros_cameras(self.views)
        self.height, self.width = map(int, cfg["image_size"])
        self.num_inference_steps = int(cfg["num_inference_steps"])
        self.sigma_shift = float(cfg["sigma_shift"])
        self.seed = int(cfg["seed"])
        self.inference_micro_batch_size = int(cfg["inference_micro_batch_size"])

        self._branch_type = _load_api().SarosBranch
        self._bind_engine(
            saros_serving_spec([cfg], engine_factory=engine_factory)
            if engine is None
            else engine
        )
        self.requires_grad_(False)
        self.eval()
        self._rollout_contract_logged = False

    @property
    def wan_module(self) -> SarosRolloutBridge:
        """Expose REHEARSAL's existing bridge protocol without a training module."""
        return self

    def train(self, mode: bool = True) -> SarosRolloutBridge:
        """Keep the bridge in evaluation mode."""
        return super().train(False)

    @torch.no_grad()
    def rollout_step(
        self, states: Mapping[str, Any], actions: Any
    ) -> WorldModelPrediction:
        """Generate exactly one dense chunk for each branch, without truncation."""
        future = _tensor(actions, torch.float32)
        batch_size = int(future.shape[0])
        frames = _uint8_frames(_tensor(states["history_frames"]))
        history_actions = _tensor(states["history_actions"], torch.float32)
        history_mask = _tensor(states["history_action_valid_mask"], torch.bool)
        native_states = _tensor(states["history_states"], torch.float32)
        state_mask = _tensor(states["history_state_valid_mask"], torch.bool)
        tasks = states.get("task_description")
        seeds = states["wan_rollout_seed"]

        branches = [
            self._branch(
                index,
                frames=frames,
                history_actions=history_actions,
                history_mask=history_mask,
                native_states=native_states,
                state_mask=state_mask,
                future=future,
                tasks=tasks,
                seeds=seeds,
            )
            for index in range(batch_size)
        ]
        predictions = self.engine.rollout(
            branches,
            embodiment=self.domain,
            prediction_frames=self.target_length,
            num_inference_steps=self.num_inference_steps,
            sigma_shift=self.sigma_shift,
            views=self.views,
        )
        actual_micro_batches = _group_sizes(predictions)
        observations = self._observations(predictions, tasks)
        if not self._rollout_contract_logged:
            _LOGGER.info(
                "Saros first rollout completed: branches=%d, batching_max_size=%d, "
                "groups=%s",
                batch_size,
                self.inference_micro_batch_size,
                actual_micro_batches,
            )
            self._rollout_contract_logged = True
        return WorldModelPrediction(
            observations=observations,
            metadata={
                "prediction_type": "dense",
                "chunk_width": self.target_length,
                "domain": self.domain,
                "native_state_dim": self.state_dim,
                "inference_micro_batch_size": self.inference_micro_batch_size,
                "actual_micro_batch_sizes": actual_micro_batches,
            },
        )

    def _branch(
        self,
        index: int,
        *,
        frames: torch.Tensor,
        history_actions: torch.Tensor,
        history_mask: torch.Tensor,
        native_states: torch.Tensor,
        state_mask: torch.Tensor,
        future: torch.Tensor,
        tasks: list[str] | tuple[str, ...],
        seeds: list[int] | tuple[int, ...],
    ) -> Any:
        """One branch's request: its views, history, future actions and seed."""
        reference = self.adapter.action_reference(
            native_states[index, -1], bool(state_mask[index, -1])
        )
        return self._branch_type(
            # [C,V,H,W,3] -> private full-view [V,C,H,W,3] copies, without
            # resize, crop or channel swap.
            condition_images=frames[index].permute(1, 0, 2, 3, 4).numpy().copy(),
            actions=torch.cat((history_actions[index], future[index])).numpy(),
            task=str(tasks[index]),
            seed=int(seeds[index]),
            condition_states=native_states[index].numpy().copy(),
            action_valid_mask=torch.cat(
                (history_mask[index], torch.ones(self.target_length, dtype=torch.bool))
            ).numpy(),
            state_valid_mask=state_mask[index].numpy(),
            reference_pose_xyzw=None
            if reference is None
            else torch.as_tensor(reference, dtype=torch.float64).numpy(),
        )

    def _observations(
        self, predictions: list[Any], tasks: list[str] | tuple[str, ...]
    ) -> list[dict[str, Any]]:
        """One observation per predicted step: ``[B,H,W,3]`` views, ``[B,S]`` states.

        NumPy copies run on the calling thread, so Torch's intra-op threads
        do not compete with the engine's processes for CPU time.
        """
        if any(prediction.states is None for prediction in predictions):
            raise RuntimeError("Saros must return predicted native states.")
        # [B,V,P,H,W,3] and [B,P,S]
        frames = np.stack([np.asarray(p.frames) for p in predictions])
        states = np.stack([np.asarray(p.states, dtype=np.float32) for p in predictions])
        return [
            {
                IMAGES: {
                    camera: torch.from_numpy(
                        np.ascontiguousarray(frames[:, view, step])
                    )
                    for view, camera in enumerate(self.cameras)
                },
                "wan_native_states": torch.from_numpy(
                    np.ascontiguousarray(states[:, step])
                ),
                "task_descriptions": list(tasks),
            }
            for step in range(self.target_length)
        ]
