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

"""GigaWorld-1 forward dynamics through SGLang Diffusion.

Like Saros and Cosmos, the world-model env worker owns one
:class:`rehearsal.world_models.gigaworld.serving.GigaWorldSGLangEngine` on its GPU, in the
same interpreter. Each branch sends the current frame of every camera, its
condition native states and the chunk's action rows (fixed-base arms also the
observed EEF poses the rows are relative to); GigaWorld also keeps a latent
memory of the branch's past. The embodiment's
:class:`~rehearsal.world_models.gigaworld.adapter.GigaWorldAdapter` builds the
rows, states and reference and decodes predicted states. Frames of another
size are resized to the served views as GigaWorld's training data are
(PIL bilinear stretch). An anchor's first chunk sends the recorded
frames before it and the episode's frame 0 (the context's ``HISTORY_FRAMES``
and ``FIRST_FRAME``), which the server encodes as training did; the memory it
returns travels in the next context's metadata and goes with the branch's next
chunk. The server keeps no branch state.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import math
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rehearsal.core.observation import IMAGES, camera_images
from rehearsal.core.world_model import BaseWorldModel, WorldModelRolloutRequest
from rehearsal.core.world_model_io import (
    FIRST_FRAME,
    HISTORY_FRAMES,
    ROLLOUT_CHUNK_INDEX,
    WorldModelContext,
    WorldModelEnvOutput,
    advance_contexts,
)
from rehearsal.registry import resolve
from rehearsal.serving.sglang.diffusion.launch import (
    DiffusionClient,
    DiffusionModel,
    DiffusionSpec,
)
from rehearsal.world_models.gigaworld.adapter import (
    PREDICTED_STATES,
    gigaworld_embodiment,
)

#: The checkpoint's sidecar (``rehearsal.world_models.gigaworld.config.GIGAWORLD_CONFIG_FILENAME``).
SIDECAR = "gigaworld_config.json"
#: Folders of the GigaWorld-1 diffusers root the engine loads the frozen
#: encoders from (``rehearsal.world_models.gigaworld.serving.manifest.ASSET_FOLDERS``).
ASSET_FOLDERS = ("vae", "text_encoder", "tokenizer")
#: Context metadata: the memory the branch's last prediction returned, float32
#: ``[C, 1 + history, h, w]``; the branch's next chunk sends it back.
MEMORY = "gigaworld_memory"
#: ``world_model_env.model.serving`` of GigaWorld; the recipe sets every one
#: (``compile`` compiles every group size 1..inference_micro_batch_size at
#: startup; ``warmup`` runs each once).
SERVING_KEYS = frozenset(
    {"batching_delay_ms", "reply_timeout_s", "release_memory", "compile", "warmup"}
)


def gigaworld_serving_options(value: Any) -> dict[str, Any]:
    """Check ``world_model_env.model.serving`` for GigaWorld without importing SGLang.

    Raises:
        ValueError: A key is missing or unknown, or a value is out of range.
    """
    if not isinstance(value, Mapping) or set(value) != SERVING_KEYS:
        raise ValueError(
            f"world_model_env.model.serving must set exactly {sorted(SERVING_KEYS)}, "
            f"got {sorted(value) if isinstance(value, Mapping) else value!r}."
        )
    options = dict(value)
    for key in ("release_memory", "compile", "warmup"):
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


def resolve_state_transform(
    value: Any,
) -> Callable[[torch.Tensor], torch.Tensor] | None:
    """The ``package.module:function`` applied to every predicted native state.

    ``None`` keeps the predictions as they are. RoboCasa recipes name
    ``rehearsal.embodiments.robocasa.poses:yaw_only_base``, as its Saros adapter
    applies.

    Raises:
        ValueError: The path does not resolve to a callable.
    """
    if value is None:
        return None
    if not isinstance(value, str) or ":" not in value:
        raise ValueError(
            "world_model_env.model.state_transform must be null or "
            f"'package.module:function', got {value!r}."
        )
    transform = resolve(value, registry={}, kind="GigaWorld state transform")
    if not callable(transform):
        raise ValueError(f"GigaWorld state transform {value!r} is not callable.")
    return transform


def load_sidecar(checkpoint_dir: Any) -> dict[str, Any]:
    """The checkpoint's parsed ``gigaworld_config.json``.

    Raises:
        FileNotFoundError: The directory holds no sidecar.
    """
    path = Path(str(checkpoint_dir)).expanduser() / SIDECAR
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; not a GigaWorld checkpoint.")
    return json.loads(path.read_text())


def load_gigaworld_config(checkpoint_dir: Any) -> Any:
    """The checkpoint's ``gigaworld_config.json`` (``GigaWorldConfig``; no Torch)."""
    from rehearsal.world_models.gigaworld.config import GigaWorldConfig

    return GigaWorldConfig.from_dict(load_sidecar(checkpoint_dir))


def load_gigaworld_engine_class() -> type:
    """Validate the serving imports, including SGLang Diffusion, without a GPU."""
    from rehearsal.world_models.gigaworld import serving as api

    if importlib.util.find_spec("sglang.multimodal_gen") is None:
        raise ImportError(
            "GigaWorld serving needs SGLang Diffusion (sglang[diffusion])."
        )
    return api.GigaWorldSGLangEngine


def _served(frame: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """A uint8 ``[H, W, 3]`` frame at the served ``(height, width)``.

    PIL bilinear stretch, as GigaWorld's training data (Saros' ``resize_rgb_image``).
    """
    if frame.shape[:2] == size:
        return frame
    from PIL import Image

    resized = Image.fromarray(frame).resize(
        (size[1], size[0]), Image.Resampling.BILINEAR
    )
    return np.asarray(resized, dtype=np.uint8)


def _frame(image: Any, camera: str, size: tuple[int, int]) -> np.ndarray:
    """One camera frame as uint8 ``[H, W, 3]`` at the served size."""
    array = torch.as_tensor(image).detach().cpu()
    if array.ndim == 4 and int(array.shape[0]) == 1:
        array = array[0]
    if array.ndim != 3 or int(array.shape[-1]) != 3 or array.dtype != torch.uint8:
        raise ValueError(
            f"GigaWorld camera {camera!r} must be one uint8 RGB [H,W,3] frame, "
            f"got {tuple(array.shape)} {array.dtype}."
        )
    return _served(array.numpy(), size)


def gigaworld_serving_spec(cfg: Any, *, engine_factory: Any = None) -> DiffusionSpec:
    """Prepare the GigaWorld checkpoint and scheduler options on this worker."""
    from rehearsal.world_models.gigaworld import serving as api

    serving = gigaworld_serving_options(cfg["serving"])
    return DiffusionSpec.for_model(
        api.GigaWorldSGLangEngine if engine_factory is None else engine_factory,
        Path(str(cfg["checkpoint_dir"])).expanduser().resolve(),
        Path(str(cfg["assets_dir"])).expanduser().resolve(),
        batch_size=int(cfg["inference_micro_batch_size"]),
        serving=serving,
        compile=serving["compile"],
        warmup=serving["warmup"],
    )


class GigaWorldWorldModel(DiffusionModel, BaseWorldModel):
    """GigaWorld rollouts served by SGLang Diffusion behind the REHEARSAL ``BaseWorldModel`` API.

    Args:
        cfg: The world-model runtime config (``GigaWorldBackend.runtime_cfg``).
        engine: A borrowed client when the worker hosts the engine.
        engine_factory: Testing hook replacing ``GigaWorldSGLangEngine``.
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
        entry = gigaworld_embodiment(cfg)
        self.domain = cfg["domain"]
        self.condition_length = int(cfg["condition_length"])
        self.chunk = int(cfg["target_length"])
        self.seed = int(cfg["seed"])
        self.num_inference_steps = int(cfg["num_inference_steps"])
        self.state_transform = resolve_state_transform(cfg["state_transform"])
        checkpoint = Path(str(cfg["checkpoint_dir"])).expanduser().resolve()
        config = load_gigaworld_config(checkpoint)
        render = config.controls[config.resolve(self.domain)].render
        self.size = tuple(int(side) for side in render.view_size)
        self.adapter = entry.adapter_class()(cfg, load_sidecar(checkpoint), self.domain)

        from rehearsal.world_models.gigaworld import serving as api

        self._branch_type = api.GigaWorldBranch
        self._bind_engine(
            gigaworld_serving_spec(cfg, engine_factory=engine_factory)
            if engine is None
            else engine
        )

    def _views(self, images: Mapping[str, Any], name: str) -> np.ndarray:
        """``{camera: uint8 [..., H, W, 3]}`` at the served size in camera order, ``[V, ...]``."""
        if set(images) != set(self.cameras):
            raise ValueError(f"{name} must hold the cameras {list(self.cameras)}.")
        views = []
        for camera in self.cameras:
            array = torch.as_tensor(images[camera]).cpu().numpy()
            frames = array.reshape(-1, *array.shape[-3:])
            served = np.stack([_served(frame, self.size) for frame in frames])
            views.append(served.reshape(*array.shape[:-3], *served.shape[-3:]))
        return np.stack(views)

    def _branch(self, context: WorldModelContext, actions: torch.Tensor) -> Any:
        """The branch's current views, states, chunk, reference, seed and memory (or history)."""
        current = context.condition_observations[-1]
        frames = np.stack(
            [
                _frame(image, camera, self.size)
                for camera, image in zip(
                    self.cameras, camera_images(current, self.cameras), strict=True
                )
            ]
        )
        metadata = context.metadata
        memory = metadata.get(MEMORY)
        history = metadata.get(HISTORY_FRAMES)
        first = metadata.get(FIRST_FRAME)
        if memory is not None and (history is not None or first is not None):
            raise ValueError("A GigaWorld context carries memory or history, not both.")
        return self._branch_type(
            frames=frames,
            states=self.adapter.states(context),
            actions=actions.double().numpy(),
            task=str(context.task_description),
            # A branch's noise depends only on its chunk, not its batch.
            seed=self.seed + int(metadata.get(ROLLOUT_CHUNK_INDEX, 0)),
            memory=memory,
            history_frames=None if history is None else self._views(history, "history"),
            first_frame=None if first is None else self._views(first, "first_frame"),
            reference=self.adapter.reference(context),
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
            embodiment=self.domain,
            num_inference_steps=self.num_inference_steps,
        )
        engine_done = time.perf_counter()
        # Frames [V, P, H, W, 3] after the current one, states [P, D].
        # NumPy copies keep Torch's intra-op threads off the engine's CPUs.
        frames = np.stack([np.asarray(p.frames) for p in predictions])
        states = torch.from_numpy(
            np.stack([np.asarray(p.states, dtype=np.float32) for p in predictions])
        )
        if self.state_transform is not None:
            # Also the condition states of the next chunk.
            states = self.state_transform(states)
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
                    PREDICTED_STATES: states[:, step].contiguous(),
                    "task_descriptions": list(tasks),
                }
            )
        decoded = self.adapter.decode_observations(observations, contexts)
        truncations = None
        if decoded.truncations is not None and bool(decoded.truncations.any()):
            # Branches the embodiment cannot follow end with this chunk.
            truncations = torch.zeros(len(contexts), self.chunk, dtype=torch.bool)
            truncations[:, -1] = decoded.truncations.bool()
        next_contexts = advance_contexts(
            contexts, request.policy_actions, observations, self.condition_length
        )
        for context, prediction in zip(next_contexts, predictions, strict=True):
            # advance_contexts gave each its own metadata dict.
            context.metadata.pop(HISTORY_FRAMES, None)
            context.metadata.pop(FIRST_FRAME, None)
            context.metadata[MEMORY] = np.asarray(prediction.memory, dtype=np.float32)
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
            next_contexts=next_contexts,
            metadata=metadata,
        )
