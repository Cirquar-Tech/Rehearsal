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

"""Cosmos3 forward dynamics through SGLang Diffusion.

Like Saros, the world-model env worker owns one
:class:`rehearsal.world_models.cosmos.serving.CosmosSGLangEngine` on its GPU, in the same
interpreter (docs/world-models.md). Each branch conditions on the current
frame of every camera and its current native state; the engine predicts
``chunk_length`` frames and native states per branch, which become the
chunk's observations. The embodiment's adapter
(:mod:`rehearsal.world_models.cosmos.adapter`) encodes the branch's actions and
state and decodes the predicted states.
"""

from __future__ import annotations

import importlib
import importlib.util
import math
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from rehearsal.core.observation import IMAGES, camera_images
from rehearsal.core.world_model import BaseWorldModel, WorldModelRolloutRequest
from rehearsal.core.world_model_io import (
    ROLLOUT_CHUNK_INDEX,
    WorldModelContext,
    WorldModelEnvOutput,
    advance_contexts,
)
from rehearsal.serving.sglang.diffusion.launch import (
    DiffusionClient,
    DiffusionModel,
    DiffusionSpec,
)
from rehearsal.world_models.cosmos.adapter import PREDICTED_STATES, cosmos_embodiment
from rehearsal.world_models.cosmos.config import SERVING_CONTRACT_FILENAME
from rehearsal.world_models.cosmos.contracts import select_protocol

CONTRACT_FILENAME = SERVING_CONTRACT_FILENAME

#: ``world_model_env.model.serving`` of Cosmos; the recipe sets every one
#: (``warmup`` runs every group size 1..inference_micro_batch_size once at
#: startup).
SERVING_KEYS = frozenset(
    {"batching_delay_ms", "reply_timeout_s", "release_memory", "warmup"}
)


def cosmos_serving_options(value: Any) -> dict[str, Any]:
    """Check ``world_model_env.model.serving`` for Cosmos without importing SGLang.

    Raises:
        ValueError: A key is missing or unknown, or a value is out of range.
    """
    if not isinstance(value, Mapping) or set(value) != SERVING_KEYS:
        raise ValueError(
            f"world_model_env.model.serving must set exactly {sorted(SERVING_KEYS)}, got "
            f"{sorted(value) if isinstance(value, Mapping) else value!r}."
        )
    options = dict(value)
    for key in ("release_memory", "warmup"):
        if type(options[key]) is not bool:
            raise ValueError(f"world_model_env.model.serving.{key} must be boolean.")
    for key, positive in (("batching_delay_ms", False), ("reply_timeout_s", True)):
        number = options[key]
        if (
            isinstance(number, bool)
            or not isinstance(number, (int, float))
            or not math.isfinite(number)
            or number < 0
            or (positive and number == 0)
        ):
            raise ValueError(
                f"world_model_env.model.serving.{key} must be finite and "
                f"{'positive' if positive else 'non-negative'}."
            )
        options[key] = float(number)
    return options


def load_cosmos_contract(checkpoint_dir: Any, env_type: str = "") -> Mapping[str, Any]:
    """Read a single export or the selected entry of a joint checkpoint."""
    return select_protocol(str(checkpoint_dir), env_type)[1]


def load_cosmos_engine_class() -> type:
    """Validate the serving imports, including SGLang Diffusion, without a GPU."""
    from rehearsal.world_models.cosmos import serving as api

    if importlib.util.find_spec("sglang.multimodal_gen") is None:
        raise ImportError("Cosmos serving needs SGLang Diffusion (sglang[diffusion]).")
    if importlib.util.find_spec("flash_attn_3") is None:
        raise ImportError("Cosmos serving requires flash_attn_3.")
    return api.CosmosSGLangEngine


def _view(image: Any, camera: str, size: tuple[int, int]) -> np.ndarray:
    """One camera frame as uint8 ``[H,W,3]`` at the content size (PIL bilinear)."""
    array = torch.as_tensor(image).detach().cpu()
    if array.ndim == 4 and int(array.shape[0]) == 1:
        array = array[0]
    if array.ndim != 3 or array.shape[-1] != 3 or array.dtype != torch.uint8:
        raise ValueError(
            f"Cosmos camera {camera!r} must be one uint8 RGB [H,W,3] frame, "
            f"got {tuple(array.shape)} {array.dtype}."
        )
    height, width = size
    if tuple(array.shape[:2]) == (height, width):
        return array.numpy()
    resized = Image.fromarray(array.numpy()).resize(
        (width, height), Image.Resampling.BILINEAR
    )
    return np.asarray(resized, dtype=np.uint8)


def cosmos_serving_spec(cfg: Any, *, engine_factory: Any = None) -> DiffusionSpec:
    """Prepare the Cosmos checkpoint and scheduler options on this worker."""
    from rehearsal.world_models.cosmos import serving as api

    serving = cosmos_serving_options(cfg["serving"])
    return DiffusionSpec.for_model(
        api.CosmosSGLangEngine if engine_factory is None else engine_factory,
        Path(str(cfg["checkpoint_dir"])).expanduser().resolve(),
        batch_size=int(cfg["inference_micro_batch_size"]),
        serving=serving,
        warmup=serving["warmup"],
    )


class CosmosWorldModel(DiffusionModel, BaseWorldModel):
    """Cosmos3 rollouts served by SGLang Diffusion behind the REHEARSAL ``BaseWorldModel`` API.

    Args:
        cfg: The world-model runtime config (``CosmosBackend.runtime_cfg``).
        engine: A borrowed client when the worker hosts the engine.
        engine_factory: Testing hook replacing ``CosmosSGLangEngine``.
    """

    def __init__(
        self,
        cfg: Any,
        *,
        engine: DiffusionClient | None = None,
        engine_factory: Any = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.cameras = tuple(str(camera) for camera in cfg["cameras"])
        entry = cosmos_embodiment(cfg)
        self.condition_length = int(cfg["condition_length"])
        self.chunk = int(cfg["target_length"])
        self.seed = int(cfg["seed"])
        self.num_inference_steps = int(cfg["num_inference_steps"])
        self.sigma_shift = float(cfg["sigma_shift"])
        checkpoint = Path(str(cfg["checkpoint_dir"])).expanduser().resolve()
        self.contract_id, self.contract = select_protocol(checkpoint, entry.embodiment)
        self.pad = cfg["view_padding_y"]
        self.size = (
            int(self.contract["height"]) - 2 * self.pad,
            int(self.contract["width"]),
        )
        self.adapter = entry.adapter_class()(cfg, self.contract, checkpoint)

        from rehearsal.world_models.cosmos import serving as api

        self._branch_type = api.CosmosBranch
        self._bind_engine(
            cosmos_serving_spec(cfg, engine_factory=engine_factory)
            if engine is None
            else engine
        )

    def _branch(self, context: WorldModelContext, actions: torch.Tensor) -> Any:
        """The branch's current views and native state, its native chunk and its seed."""
        current = context.condition_observations[-1]
        frames = np.stack(
            [
                _view(image, camera, self.size)
                for camera, image in zip(
                    self.cameras, camera_images(current, self.cameras), strict=True
                )
            ]
        )
        if self.pad:
            frames = np.pad(frames, ((0, 0), (self.pad, self.pad), (0, 0), (0, 0)))
        chunk_index = context.metadata.get(ROLLOUT_CHUNK_INDEX, 0)
        return self._branch_type(
            frames=frames,
            actions=actions.numpy(),
            state=self.adapter.native_state(context),
            task=str(context.task_description),
            # A branch's noise depends only on its chunk, not its batch.
            seed=self.seed + chunk_index,
            contract_id=self.contract_id,
        )

    @torch.no_grad()
    def rollout(self, request: WorldModelRolloutRequest) -> WorldModelEnvOutput:
        contexts = request.contexts
        started = time.perf_counter()
        actions = self.adapter.adapt_actions(
            contexts, torch.as_tensor(request.actions).detach().cpu().float()
        )
        branches = [
            self._branch(context, chunk) for context, chunk in zip(contexts, actions)
        ]
        prepared = time.perf_counter()
        predictions = self.engine.rollout(
            branches,
            num_inference_steps=self.num_inference_steps,
            sigma_shift=self.sigma_shift,
        )
        engine_done = time.perf_counter()
        # Row 0 reconstructs the input; rows 1..T are the chunk. NumPy copies
        # keep Torch's intra-op threads off the engine's CPUs (as for Saros).
        # Strip training-only borders before any consumer sees a prediction.
        rows = slice(self.pad, self.pad + self.size[0])
        frames = np.stack([np.asarray(p.frames)[:, 1:, rows] for p in predictions])
        states = np.stack(
            [np.asarray(p.states, dtype=np.float32)[1:] for p in predictions]
        )
        tasks = [context.task_description for context in contexts]
        observations = []
        for step in range(self.chunk):
            observations.append(
                {
                    IMAGES: {
                        camera: torch.from_numpy(
                            np.ascontiguousarray(frames[:, view, step])
                        )
                        for view, camera in enumerate(self.cameras)
                    },
                    PREDICTED_STATES: torch.from_numpy(
                        np.ascontiguousarray(states[:, step])
                    ),
                    "task_descriptions": list(tasks),
                }
            )
        decoded = self.adapter.decode_observations(observations, contexts)
        truncations = None
        if decoded.truncations is not None and bool(decoded.truncations.any()):
            # Branches the embodiment cannot follow end with this chunk.
            truncations = torch.zeros(len(contexts), self.chunk, dtype=torch.bool)
            truncations[:, -1] = decoded.truncations.bool()
        metadata: dict[str, Any] = {
            "prediction_type": "dense",
            "chunk_width": self.chunk,
            "timing": {
                "prepare_time": prepared - started,
                "engine_time": engine_done - prepared,
                "postprocess_time": time.perf_counter() - engine_done,
            },
        }
        if decoded.stats:
            metadata["stats"] = dict(decoded.stats)
        return WorldModelEnvOutput(
            observations=observations,
            truncations=truncations,
            next_contexts=advance_contexts(
                contexts, request.policy_actions, observations, self.condition_length
            ),
            metadata=metadata,
        )
