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

"""In-process client that owns an SGLang Diffusion server of Cosmos3 world-model replicas.

The process lifecycle uses Rehearsal's shared
:class:`rehearsal.serving.sglang.diffusion.engine.SGLangEngine`: it starts SGLang's
scheduler and GPU-worker processes from the caller's interpreter on free ports,
submits one request per branch concurrently so the scheduler can group them,
guards every wait with a reply timeout and a worker watchdog, releases and
resumes GPU memory (sleep/wake) and terminates the whole process tree on
shutdown. :class:`CosmosSGLangEngine` supplies the Cosmos plugin, the request
contract and the validation against the checkpoint's ``cosmos_wm_serving.json``,
and writes the model directory SGLang loads the checkpoint from
(:mod:`~rehearsal.world_models.cosmos.serving.manifest`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rehearsal.serving.sglang.diffusion.engine import SGLangEngine, SGLangServerBackend

from ..contracts import load_protocols
from .contract import (
    DEFAULT_NUM_INFERENCE_STEPS,
    DEFAULT_SIGMA_SHIFT,
    PIPELINE_NAME,
    PLUGIN_MODULE,
    CosmosBranch,
    CosmosPrediction,
    CosmosServingError,
    CosmosServingTimeout,
    request_signature,
    validate_branch,
)
from .manifest import write_model_directory


class CosmosSGLangBackend(SGLangServerBackend):
    """The SGLang calls the engine makes, with the Cosmos plugin and request type."""

    plugin_module = PLUGIN_MODULE
    error = CosmosServingError
    label = "Cosmos serving"

    def make_request(
        self,
        server_args: Any,
        *,
        request_id: str,
        branch: CosmosBranch,
        signature: Mapping[str, Any],
    ) -> Any:
        """Build one prepared SGLang request carrying ``branch``."""
        from .pipeline import make_request

        return make_request(server_args, branch, signature, request_id=request_id)


class CosmosSGLangEngine(SGLangEngine):
    """Serve Cosmos3 forward-dynamics rollouts from SGLang replicas owned by this process.

    The Cosmos3 DiT runs on SGLang's own components: the
    ``Cosmos3OmniTransformer`` subclass registered in SGLang's ``ModelRegistry``,
    SGLang's VAE and UniPC scheduler, all loaded by SGLang's loaders, in a
    pipeline of six stages (:mod:`rehearsal.world_models.cosmos.serving.pipeline`).

    Args:
        checkpoint: Converted diffusers-layout checkpoint directory
            (:mod:`rehearsal.world_models.cosmos.config`).
        gpu: First CUDA device; replica ``r`` runs on device ``gpu + r``.
        dp_size: Independent replicas; requests are distributed round-robin.
        batching_max_size: Largest group the scheduler forms per replica.
        batching_delay_ms: How long the scheduler waits to fill a group.
        warmup: Run every group size ``1..batching_max_size`` once at startup.
        reply_timeout_s: Longest wait for any reply.
        model_cache_dir: Where the SGLang model directory is written
            (``~/.cache/rehearsal/sglang_diffusion`` by default).
        server_args: Extra SGLang ``ServerArgs`` keyword arguments; they cannot
            override the arguments above. ``master_port`` and ``scheduler_port``
            default to free ports the OS picks.
        backend: Testing hook replacing :class:`CosmosSGLangBackend`.

    Raises:
        ValueError: An argument is invalid.
        FileNotFoundError: The checkpoint or its serving contract is missing.
        CosmosServingError: The server failed to start.
    """

    _plugin_module = PLUGIN_MODULE
    _pipeline_name = PIPELINE_NAME
    _error = CosmosServingError
    _timeout_error = CosmosServingTimeout
    _client_thread_name = "cosmos-sglang-client"
    _request_prefix = "cosmos"

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        gpu: int = 0,
        dp_size: int = 1,
        batching_max_size: int = 8,
        batching_delay_ms: float = 50.0,
        warmup: bool = True,
        reply_timeout_s: float = 1800.0,
        model_cache_dir: str | Path | None = None,
        server_args: Mapping[str, Any] | None = None,
        backend: Any = None,
    ) -> None:
        if not isinstance(warmup, bool):
            raise ValueError("warmup must be a bool")
        checkpoint = Path(checkpoint).expanduser().resolve(strict=True)
        self.contracts = load_protocols(checkpoint)
        self.checkpoint = checkpoint
        directory = write_model_directory(checkpoint, cache_root=model_cache_dir)
        super().__init__(
            directory,
            gpu=gpu,
            dp_size=dp_size,
            batching_max_size=batching_max_size,
            batching_delay_ms=batching_delay_ms,
            reply_timeout_s=reply_timeout_s,
            pipeline_config={
                "checkpoint_path": str(checkpoint),
                "warmup": warmup,
                "warmup_group_size": batching_max_size,
            },
            server_args=server_args,
            backend=backend,
        )

    def _create_backend(self) -> Any:
        return CosmosSGLangBackend()

    def _build_requests(
        self,
        branches: Sequence[CosmosBranch],
        *,
        num_inference_steps: int = DEFAULT_NUM_INFERENCE_STEPS,
        sigma_shift: float = DEFAULT_SIGMA_SHIFT,
    ) -> list[Any]:
        branches = list(branches)
        if not branches or not all(isinstance(item, CosmosBranch) for item in branches):
            raise ValueError("branches must be a non-empty sequence of CosmosBranch")
        signatures = []
        for branch in branches:
            if branch.contract_id not in self.contracts:
                raise ValueError(f"Unknown Cosmos contract_id {branch.contract_id!r}.")
            validate_branch(branch, self.contracts[branch.contract_id])
            signatures.append(
                request_signature(
                    branch,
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
        self, results: Sequence[Any], branches: Sequence[CosmosBranch], **kwargs: Any
    ) -> list[Any]:
        if len(branches) != len(results):
            raise CosmosServingError(
                "The Cosmos server returned the wrong number of branches."
            )
        predictions = []
        for index, result in enumerate(results):
            error = self._output_error(result)
            if error:
                raise CosmosServingError(
                    f"branch {index} failed on the server: {error}"
                )
            output = getattr(result, "output", None)
            if not isinstance(output, (list, tuple)) or len(output) != 1:
                raise CosmosServingError(
                    f"branch {index} returned an unexpected output"
                )
            frames, states, info = output[0]
            expected = branches[index].contract_id
            if info.get("contract_id", "") != expected:
                raise CosmosServingError(
                    f"branch {index} returned a different Cosmos contract_id than {expected!r}"
                )
            predictions.append(CosmosPrediction(frames, states, dict(info)))
        return predictions

    @property
    def contract(self) -> Mapping[str, Any]:
        """The served checkpoint's ``cosmos_wm_serving.json``."""
        if "" not in self.contracts:
            raise ValueError("Use contracts[contract_id] on a joint Cosmos engine.")
        return self.contracts[""]

    def rollout(
        self,
        branches: Sequence[CosmosBranch],
        *,
        num_inference_steps: int = DEFAULT_NUM_INFERENCE_STEPS,
        sigma_shift: float = DEFAULT_SIGMA_SHIFT,
    ) -> list[CosmosPrediction]:
        """Predict every branch; the scheduler groups them into batched rollouts.

        Each branch is one request, submitted concurrently; compatible requests
        are grouped up to ``batching_max_size`` per replica. A branch's noise
        depends only on its own seed.

        Returns:
            One :class:`CosmosPrediction` per branch, in input order.

        Raises:
            ValueError: A branch disagrees with the checkpoint.
            CosmosServingError: The server is asleep, shut down, failed a
                request or lost a worker.
            CosmosServingTimeout: A reply did not arrive in time.
        """
        return self._serve(
            branches, num_inference_steps=num_inference_steps, sigma_shift=sigma_shift
        )

    def __enter__(self) -> CosmosSGLangEngine:
        return self
