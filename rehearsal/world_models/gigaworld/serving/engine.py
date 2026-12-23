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

"""In-process client that owns an SGLang Diffusion server of GigaWorld replicas.

The process lifecycle uses Rehearsal's shared
:class:`rehearsal.serving.sglang.diffusion.engine.SGLangEngine`: it starts SGLang's
scheduler and GPU-worker processes from the caller's interpreter on free ports,
submits one request per branch concurrently so the scheduler can group them,
guards every wait with a reply timeout and a worker watchdog, releases and
resumes GPU memory (sleep/wake) and terminates the whole process tree on
shutdown. :class:`GigaWorldSGLangEngine` supplies the GigaWorld plugin, the
request contract and the validation against the checkpoint's
``gigaworld_config.json``, and writes the model directory SGLang loads the
checkpoint and the GigaWorld-1 assets from (:mod:`~rehearsal.world_models.gigaworld.serving.manifest`).

The engine serves predictions only and keeps no branch state: the caller holds
each branch's memory and sends it with the branch's next chunk.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rehearsal.serving.sglang.diffusion.engine import SGLangEngine, SGLangServerBackend

from ..config import GIGAWORLD_CONFIG_FILENAME, GigaWorldConfig
from .contract import (
    DEFAULT_NUM_INFERENCE_STEPS,
    PIPELINE_NAME,
    PLUGIN_MODULE,
    GigaWorldBranch,
    GigaWorldPrediction,
    GigaWorldServingError,
    GigaWorldServingTimeout,
    request_signature,
    validate_branch,
)
from .manifest import checkpoint_directory, write_model_directory


class GigaWorldSGLangBackend(SGLangServerBackend):
    """The SGLang calls the engine makes, with the GigaWorld plugin and request type."""

    plugin_module = PLUGIN_MODULE
    error = GigaWorldServingError
    label = "GigaWorld serving"

    def make_request(
        self,
        server_args: Any,
        *,
        request_id: str,
        branch: GigaWorldBranch,
        signature: Mapping[str, Any],
    ) -> Any:
        """Build one prepared SGLang request carrying ``branch``."""
        from .pipeline import make_request

        return make_request(server_args, branch, signature, request_id=request_id)


class GigaWorldSGLangEngine(SGLangEngine):
    """Serve GigaWorld chunk predictions from SGLang replicas owned by this process.

    The GigaWorld DiT runs on SGLang's own components: the Helios transformer
    subclass registered in SGLang's ``ModelRegistry``, SGLang's Wan VAE, UMT5
    encoder and UniPC scheduler, all loaded by SGLang's loaders, in a pipeline
    of six stages (:mod:`rehearsal.world_models.gigaworld.serving.pipeline`).

    Args:
        checkpoint: Portable checkpoint directory (``model.safetensors`` and
            ``gigaworld_config.json``), or its ``model.safetensors``.
        assets: GigaWorld-1 diffusers root holding ``vae/``, ``text_encoder/``
            and ``tokenizer/``.
        gpu: First CUDA device; replica ``r`` runs on device ``gpu + r``.
        dp_size: Independent replicas; requests are distributed round-robin.
        batching_max_size: Largest group the scheduler forms per replica.
        batching_delay_ms: How long the scheduler waits to fill a group.
        compile: ``torch.compile`` the transformer blocks; every group size
            ``1..batching_max_size`` is compiled at startup, so serving never
            compiles.
        warmup: Run every group size once at startup (always on with ``compile``).
        reply_timeout_s: Longest wait for any reply.
        model_cache_dir: Where the SGLang model directory is written
            (``~/.cache/rehearsal/sglang_diffusion`` by default).
        server_args: Extra SGLang ``ServerArgs`` keyword arguments; they cannot
            override the arguments above. ``master_port`` and ``scheduler_port``
            default to free ports the OS picks.
        backend: Testing hook replacing :class:`GigaWorldSGLangBackend`.

    Raises:
        ValueError: An argument is invalid.
        FileNotFoundError: The checkpoint, its sidecar or an asset folder is missing.
        GigaWorldServingError: The server failed to start.
    """

    _plugin_module = PLUGIN_MODULE
    _pipeline_name = PIPELINE_NAME
    _error = GigaWorldServingError
    _timeout_error = GigaWorldServingTimeout
    _client_thread_name = "gigaworld-sglang-client"
    _request_prefix = "gigaworld"

    def __init__(
        self,
        checkpoint: str | Path,
        assets: str | Path,
        *,
        gpu: int = 0,
        dp_size: int = 1,
        batching_max_size: int = 8,
        batching_delay_ms: float = 50.0,
        compile: bool = False,
        warmup: bool = True,
        reply_timeout_s: float = 1800.0,
        model_cache_dir: str | Path | None = None,
        server_args: Mapping[str, Any] | None = None,
        backend: Any = None,
    ) -> None:
        for name, value in (("compile", compile), ("warmup", warmup)):
            if not isinstance(value, bool):
                raise ValueError(f"{name} must be a bool")
        directory = checkpoint_directory(checkpoint)
        model_path = write_model_directory(
            directory, assets, cache_root=model_cache_dir
        )
        self._config = GigaWorldConfig.load(directory / GIGAWORLD_CONFIG_FILENAME)
        self.checkpoint = directory
        self.assets = Path(assets).expanduser().resolve(strict=True)
        super().__init__(
            model_path,
            gpu=gpu,
            dp_size=dp_size,
            batching_max_size=batching_max_size,
            batching_delay_ms=batching_delay_ms,
            reply_timeout_s=reply_timeout_s,
            pipeline_config={
                "checkpoint_path": str(directory),
                "compile_blocks": compile,
                "warmup": warmup,
                "warmup_group_size": batching_max_size,
            },
            server_args=server_args,
            backend=backend,
        )

    def _create_backend(self) -> Any:
        return GigaWorldSGLangBackend()

    def _build_requests(
        self,
        branches: Sequence[GigaWorldBranch],
        *,
        embodiment: str,
        num_inference_steps: int = DEFAULT_NUM_INFERENCE_STEPS,
    ) -> list[Any]:
        branches = list(branches)
        if not branches or not all(
            isinstance(item, GigaWorldBranch) for item in branches
        ):
            raise ValueError("branches must be a non-empty sequence of GigaWorldBranch")
        signatures = []
        for branch in branches:
            name = validate_branch(branch, self._config, embodiment)
            signatures.append(
                request_signature(
                    branch, embodiment=name, num_inference_steps=num_inference_steps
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
        self,
        results: Sequence[Any],
        branches: Sequence[GigaWorldBranch],
        *,
        embodiment: str,
        **kwargs: Any,
    ) -> list[Any]:
        if len(branches) != len(results):
            raise GigaWorldServingError(
                "The GigaWorld server returned the wrong number of branches."
            )
        expected = self._config.embodiments.get(self._config.resolve(embodiment)).name
        predictions = []
        for index, result in enumerate(results):
            error = self._output_error(result)
            if error:
                raise GigaWorldServingError(
                    f"branch {index} failed on the server: {error}"
                )
            output = getattr(result, "output", None)
            if not isinstance(output, (list, tuple)) or len(output) != 1:
                raise GigaWorldServingError(
                    f"branch {index} returned an unexpected output"
                )
            frames, states, memory, info = output[0]
            if ("embodiment" in info or len(self._config.controls) > 1) and info.get(
                "embodiment"
            ) != expected:
                raise GigaWorldServingError(
                    f"branch {index} returned a different GigaWorld embodiment than {expected!r}"
                )
            predictions.append(GigaWorldPrediction(frames, states, memory, dict(info)))
        return predictions

    @property
    def config(self) -> GigaWorldConfig:
        """The served checkpoint's ``gigaworld_config.json``."""
        return self._config

    def rollout(
        self,
        branches: Sequence[GigaWorldBranch],
        *,
        embodiment: str,
        num_inference_steps: int = DEFAULT_NUM_INFERENCE_STEPS,
    ) -> list[GigaWorldPrediction]:
        """Predict the next chunk of every branch; the scheduler groups them.

        Each branch is one request, submitted concurrently; compatible requests
        are grouped up to ``batching_max_size`` per replica. A branch's noise
        depends only on its own seed. Include the returned memory in the next window.

        Args:
            branches: Branches to predict.
            embodiment: Embodiment name (or a dataset used by exactly one).
            num_inference_steps: UniPC steps.

        Returns:
            One :class:`GigaWorldPrediction` per branch, in input order.

        Raises:
            ValueError: A branch disagrees with the checkpoint.
            GigaWorldServingError: The server is asleep, shut down, failed a
                request or lost a worker.
            GigaWorldServingTimeout: A reply did not arrive in time.
        """
        return self._serve(
            branches, embodiment=embodiment, num_inference_steps=num_inference_steps
        )

    def __enter__(self) -> GigaWorldSGLangEngine:
        return self
