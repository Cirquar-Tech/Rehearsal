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

"""In-process client that owns an SGLang Diffusion server of Saros replicas.

:class:`SarosSGLangEngine` starts SGLang's scheduler and GPU-worker processes
from the caller's interpreter, submits one request per branch concurrently
through SGLang's asynchronous scheduler client so the scheduler can group
them, and owns the worker processes until :meth:`SarosSGLangEngine.shutdown`.
The process lifecycle is the model-neutral
:class:`rehearsal.serving.sglang.diffusion.engine.SGLangEngine`; this module supplies the
Saros plugin, request contract and checkpoint validation, and writes the model
directory SGLang loads Saros from (:mod:`~rehearsal.world_models.saros.serving.manifest`).

The engine serves predictions only. The application keeps its own training
backend (FSDP, optimizer), reward and termination logic, and decides when the
server sleeps, wakes or receives new weights.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from rehearsal.serving.sglang.diffusion.engine import (
    SGLangEngine,
    SGLangServerBackend,
    terminate_process_tree,
)

from ..world_model import SAROS_CONFIG_FILENAME, CameraView, SarosConfig
from .contract import (
    PIPELINE_NAME,
    PLUGIN_MODULE,
    SarosBranch,
    SarosPrediction,
    SarosServingAssets,
    SarosServingError,
    SarosServingShape,
    SarosServingTimeout,
    canonical_views_json,
    request_signature,
    validate_branch,
)
from .manifest import write_model_directory


class SGLangBackend(SGLangServerBackend):
    """The SGLang 0.5.22 calls the engine makes; tests substitute a fake."""

    plugin_module = PLUGIN_MODULE
    error = SarosServingError
    label = "Saros serving"

    def make_request(
        self,
        server_args: Any,
        *,
        request_id: str,
        branch: SarosBranch,
        signature: Mapping[str, Any],
    ) -> Any:
        """Build one prepared SGLang request carrying ``branch``."""
        from .pipeline import make_request

        return make_request(server_args, branch, signature, request_id=request_id)


__all__ = ["SGLangBackend", "SarosSGLangEngine", "terminate_process_tree"]


class SarosSGLangEngine(SGLangEngine):
    """Serve Saros rollouts from SGLang Diffusion replicas owned by this process.

    Saros runs on SGLang's own components: the Saros DiT registered in SGLang's
    ``ModelRegistry`` and SGLang's VAE, UMT5 encoder and scheduler, all loaded
    by SGLang's loaders, in a pipeline of six stages
    (:mod:`rehearsal.world_models.saros.serving.pipeline`). Every request is one branch of one
    chunk.

    Args:
        checkpoint: Portable ``model.safetensors`` with ``saros_config.json``
            beside it.
        assets: The frozen Wan2.2-TI2V-5B components: :class:`SarosServingAssets`
            or a ``Wan2.2-TI2V-5B-Diffusers`` directory (``vae/``,
            ``text_encoder/``, ``tokenizer/``).
        gpu: First CUDA device; replica ``r`` runs on device ``gpu + r``.
        dp_size: Independent replicas; requests are distributed round-robin.
        batching_max_size: Largest group the scheduler forms per replica.
        batching_delay_ms: How long the scheduler waits to fill a group.
        compile: ``torch.compile`` the DiT blocks (off by default: the eager
            blocks are about as fast, and compiling adds about a minute to
            startup).
        warmup_shapes: Request shapes run at startup for every group size
            ``1..batching_max_size`` (and every text bucket when compiled);
            required when ``compile`` is on.
        reply_timeout_s: Longest wait for any reply; a rollout raises
            :class:`SarosServingTimeout` instead of waiting forever.
        performance: VAE micro-batch sizes.
        model_cache_dir: Where the SGLang model directory is written
            (``~/.cache/rehearsal/sglang_diffusion`` by default).
        server_args: Extra SGLang ``ServerArgs`` keyword arguments (for
            example ``scheduler_port``); they cannot override the arguments
            above. Unless named here, ``master_port`` and ``scheduler_port``
            are free ports the OS picks, so engines started together on one
            host do not collide on SGLang's defaults.
        backend: Testing hook replacing :class:`SGLangBackend`.

    Raises:
        ValueError: An argument is invalid.
        FileNotFoundError: The checkpoint, its sidecar or an asset is missing.
        SarosServingError: The server failed to start.
    """

    _plugin_module = PLUGIN_MODULE
    _pipeline_name = PIPELINE_NAME
    _error = SarosServingError
    _timeout_error = SarosServingTimeout
    _client_thread_name = "saros-sglang-client"
    _request_prefix = "saros"

    def __init__(
        self,
        checkpoint: str | Path,
        assets: SarosServingAssets | str | Path,
        *,
        gpu: int = 0,
        dp_size: int = 1,
        batching_max_size: int = 1,
        batching_delay_ms: float = 50.0,
        compile: bool = False,
        warmup_shapes: Sequence[SarosServingShape | Mapping[str, Any]] = (),
        reply_timeout_s: float = 1800.0,
        performance: Optional[Mapping[str, Any]] = None,
        model_cache_dir: Optional[str | Path] = None,
        server_args: Optional[Mapping[str, Any]] = None,
        backend: Any = None,
    ) -> None:
        for name, value, minimum in (
            ("gpu", gpu, 0),
            ("dp_size", dp_size, 1),
            ("batching_max_size", batching_max_size, 1),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(
                    f"{name} must be an integer >= {minimum}, got {value!r}"
                )
        if not isinstance(compile, bool):
            raise ValueError("compile must be a bool")
        delay = float(batching_delay_ms)
        if not delay >= 0:
            raise ValueError("batching_delay_ms must be non-negative")
        shapes = [
            shape
            if isinstance(shape, SarosServingShape)
            else SarosServingShape.from_dict(shape)
            for shape in warmup_shapes
        ]
        if compile and not shapes:
            raise ValueError(
                "compile=True requires warmup_shapes so that compilation never happens "
                "while serving; declare the served shapes or pass compile=False"
            )
        checkpoint = Path(checkpoint).expanduser().resolve(strict=True)
        sidecar = checkpoint.parent / SAROS_CONFIG_FILENAME
        self._world_model_config = SarosConfig.load(sidecar)
        for shape in shapes:
            self._resolve(shape.embodiment)
        self.checkpoint = checkpoint
        if not isinstance(assets, SarosServingAssets):
            assets = SarosServingAssets.from_directory(assets)
        directory = write_model_directory(
            checkpoint, self._world_model_config, assets, cache_root=model_cache_dir
        )
        super().__init__(
            directory,
            gpu=gpu,
            dp_size=dp_size,
            batching_max_size=batching_max_size,
            batching_delay_ms=delay,
            reply_timeout_s=reply_timeout_s,
            pipeline_config={
                "checkpoint_path": str(checkpoint),
                "compile_blocks": compile,
                "warmup_shapes": [shape.to_dict() for shape in shapes],
                "performance": dict(performance or {}),
            },
            server_args=server_args,
            backend=backend,
        )

    # ------------------------------------------------------------------ helpers
    def _create_backend(self) -> Any:
        return SGLangBackend()

    def _resolve(self, name: str) -> Any:
        registry = self._world_model_config.embodiments
        return registry.get(registry.resolve(name))

    def _build_requests(
        self,
        branches: Sequence[SarosBranch],
        *,
        embodiment: str,
        prediction_frames: int,
        num_inference_steps: int = 50,
        sigma_shift: float = 5.0,
        views: Optional[Sequence[Any]] = None,
    ) -> list[Any]:
        branches = list(branches)
        if not branches or not all(isinstance(item, SarosBranch) for item in branches):
            raise ValueError("branches must be a non-empty sequence of SarosBranch")
        spec = self._resolve(embodiment)
        if views is None:
            views = [camera.to_dict() for camera in spec.visual.cameras]
        camera_views = [
            view if isinstance(view, CameraView) else CameraView.from_dict(view)
            for view in views
        ]
        spec.visual.validate_views(camera_views)
        views_json = canonical_views_json(camera_views)
        joint_state = self._world_model_config.joint_state
        signatures = []
        for branch in branches:
            validate_branch(branch, spec, joint_state=joint_state)
            history = int(branch.condition_images.shape[1]) - 1
            if len(branch.actions) != history + int(prediction_frames):
                raise ValueError(
                    "Saros serving predicts one chunk per request: a branch needs "
                    f"{history} history and {prediction_frames} future actions, "
                    f"got {len(branch.actions)}"
                )
            signatures.append(
                request_signature(
                    branch,
                    embodiment=spec.name,
                    views_json=views_json,
                    prediction_frames=prediction_frames,
                    num_inference_steps=num_inference_steps,
                    sigma_shift=sigma_shift,
                )
            )
        backend = self._resources.backend
        return [
            backend.make_request(
                self._resources.server_args,
                request_id=self._next_request_id(),
                branch=branch,
                signature=signature,
            )
            for branch, signature in zip(branches, signatures)
        ]

    def _parse_outputs(
        self, results: Sequence[Any], *args: Any, **kwargs: Any
    ) -> list[Any]:
        predictions = []
        for index, result in enumerate(results):
            error = self._output_error(result)
            if error:
                raise SarosServingError(f"branch {index} failed on the server: {error}")
            output = getattr(result, "output", None)
            if not isinstance(output, (list, tuple)) or len(output) != 1:
                raise SarosServingError(f"branch {index} returned an unexpected output")
            frames, states, timestamps, info = output[0]
            predictions.append(SarosPrediction(frames, states, timestamps, dict(info)))
        return predictions

    # --------------------------------------------------------------------- API
    @property
    def world_model_config(self) -> SarosConfig:
        """The served checkpoint's configuration (embodiments, temporal specs)."""
        return self._world_model_config

    def rollout(
        self,
        branches: Sequence[SarosBranch],
        *,
        embodiment: str,
        prediction_frames: int,
        num_inference_steps: int = 50,
        sigma_shift: float = 5.0,
        views: Optional[Sequence[Any]] = None,
    ) -> list[SarosPrediction]:
        """Predict every branch; the scheduler groups them into batched rollouts.

        Each branch is one request, submitted concurrently. Compatible requests
        (same shape and settings) are grouped up to ``batching_max_size`` per
        replica; a branch's noise depends only on its own seed.

        Args:
            branches: Branches to predict.
            embodiment: Embodiment name (or a dataset used by exactly one).
            prediction_frames: Predicted frames; every branch holds its
                ``C - 1`` history actions and exactly this many future actions
                (one chunk).
            num_inference_steps: Denoising steps per chunk.
            sigma_shift: Positive scheduler shift.
            views: Camera dictionaries in image order; defaults to the
                embodiment's canonical cameras.

        Returns:
            One :class:`SarosPrediction` per branch, in input order.

        Raises:
            ValueError: A branch disagrees with the checkpoint.
            SarosServingError: The server is asleep, shut down, failed a
                request or lost a worker.
            SarosServingTimeout: A reply did not arrive in time.
        """
        return self._serve(
            branches,
            embodiment=embodiment,
            prediction_frames=prediction_frames,
            num_inference_steps=num_inference_steps,
            sigma_shift=sigma_shift,
            views=views,
        )

    def __enter__(self) -> "SarosSGLangEngine":
        return self
