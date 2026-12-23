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

"""Bind model-specific Diffusion factories to the shared SGLang launcher."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass, replace
from functools import partial
from typing import Any

from rehearsal.serving.sglang.launcher import launch
from rehearsal.utils.ports import engine_server_args


@dataclass(frozen=True)
class DiffusionSpec:
    """A worker-local factory accepting the reserved ports as ``server_args``."""

    factory: Callable[..., Any]
    release_memory: bool
    # A bare plugin factory accepts only server_args until it opts in.
    dp_size: int | None = None

    def with_replicas(self, count: int) -> DiffusionSpec:
        """Bind one logical engine to contiguous indices in its visible GPU list."""
        if type(count) is not int or count < 1:
            raise ValueError("Replica count must be a positive integer.")
        return replace(self, dp_size=count)

    @classmethod
    def for_model(
        cls,
        factory: Callable[..., Any],
        *assets: Any,
        batch_size: int,
        serving: Mapping[str, Any],
        **options: Any,
    ) -> DiffusionSpec:
        """Prepare a diffusion engine with the model's warmup options."""
        return cls(
            factory=partial(
                factory,
                *assets,
                batching_max_size=batch_size,
                batching_delay_ms=serving["batching_delay_ms"],
                reply_timeout_s=serving["reply_timeout_s"],
                **options,
            ),
            release_memory=serving["release_memory"],
            dp_size=1,
        )

    def open(self, stack: ExitStack) -> _DiffusionRuntime:
        devices = {}
        if self.dp_size is not None:
            import torch

            gpu = (
                torch.cuda.current_device()
                if self.dp_size == 1 and torch.cuda.is_available()
                else 0
            )
            devices = {"gpu": gpu, "dp_size": self.dp_size}
        engine = self.factory(
            server_args=engine_server_args(stack, self.dp_size or 1), **devices
        )
        runtime = _DiffusionRuntime(engine)
        stack.callback(runtime.close)
        return runtime


@dataclass(frozen=True, slots=True)
class DiffusionClient:
    """Only the model's prediction call crosses the host/plugin boundary."""

    rollout: Callable[..., Any]


@dataclass
class _DiffusionRuntime:
    scheduler: Any

    @property
    def endpoint(self) -> DiffusionClient:
        return DiffusionClient(self.scheduler.rollout)

    def deployment(self) -> dict[str, Any]:
        report = getattr(self.scheduler, "deployment", None)
        return report() if report else {}

    def health(self) -> bool:
        status = self.scheduler.health()
        # An occupied scheduler answers pings between batches only.
        if status["responsive"] is None:
            return status["alive"] and status["in_flight"] > 0
        return status["alive"] and status["responsive"]

    def sleep(self) -> None:
        self.scheduler.sleep()

    def wake(self) -> None:
        self.scheduler.wake()

    def close(self) -> None:
        survivors = self.scheduler.shutdown()
        if survivors:
            raise RuntimeError(
                f"Diffusion processes still alive after shutdown: {survivors}"
            )


class DiffusionModel:
    """Borrow a worker engine, or own the handle for standalone inference.

    Borrowers have no lifecycle authority. In particular, one engine shared
    across several embodiments is parked and closed only by its host.
    """

    def _bind_engine(self, source: DiffusionSpec | DiffusionClient) -> None:
        if isinstance(source, DiffusionSpec):
            self._owned_engine = launch(source)
            self.engine = self._owned_engine.endpoint
        else:
            self._owned_engine = None
            self.engine = source

    def reload(self, device: Any = None) -> dict[str, float]:
        # The engine stays on the GPU it was launched on.
        if self._owned_engine is None or not self._owned_engine.sleeping:
            return {"module_reloaded": 0.0}
        began = time.monotonic()
        self._owned_engine.wake()
        return {"module_reloaded": 1.0, "wake_seconds": time.monotonic() - began}

    def offload(self) -> dict[str, float]:
        owner = self._owned_engine
        if owner is None or owner.sleeping:
            return {"module_offloaded": 0.0}
        began = time.monotonic()
        owner.sleep()
        if not owner.sleeping:
            return {"module_offloaded": 0.0}
        return {"module_offloaded": 1.0, "sleep_seconds": time.monotonic() - began}

    def close(self) -> None:
        if self._owned_engine is not None:
            self._owned_engine.close()
