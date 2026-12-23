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

"""Run blocking model calls off the event loop, and the batched-service base.

Policies, world models and reward models expose synchronous batch calls. A
service runs them on its own worker threads, so the rollout's event loop keeps
scheduling other branches while a batch is on the GPU or waiting on HTTP.
"""

from __future__ import annotations

import asyncio
import functools
import threading
from collections.abc import Callable, Hashable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Generic, TypeVar

import torch

from rehearsal.services.batcher import AsyncBatcher

Item = TypeVar("Item")
Result = TypeVar("Result")


class ModelExecutor:
    """Dedicated threads for one model's blocking calls.

    Each call runs under ``torch.no_grad`` (grad mode is per thread) and, for
    an indexed CUDA device, with that device current on its thread.

    Args:
        threads: Calls that may run at once.
        device: The model's device, made current on every thread.
        name: Thread name prefix.
    """

    def __init__(
        self,
        *,
        threads: int = 1,
        device: str | torch.device | None = None,
        name: str = "model",
    ) -> None:
        self.device = None if device is None else torch.device(device)
        self._pool = ThreadPoolExecutor(
            max_workers=int(threads),
            thread_name_prefix=name,
            initializer=self._init_thread,
        )

    def _init_thread(self) -> None:
        if (
            self.device is not None
            and self.device.type == "cuda"
            and self.device.index is not None
        ):
            torch.cuda.set_device(self.device)

    @staticmethod
    def _call(fn: Callable[..., Any], args: tuple, kwargs: dict) -> Any:
        with torch.no_grad():
            return fn(*args, **kwargs)

    async def run(self, fn: Callable[..., Result], /, *args, **kwargs) -> Result:
        """``fn(*args, **kwargs)`` on one of the executor's threads."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._pool, functools.partial(self._call, fn, args, kwargs)
        )

    def close(self) -> None:
        """Wait for running calls, then stop the threads."""
        self._pool.shutdown(wait=True)


class BatchedService(Generic[Item, Result]):
    """A model behind an :class:`AsyncBatcher` and a :class:`ModelExecutor`.

    Subclasses implement :meth:`_run_batch_blocking`, which turns one batch of
    items into one result per item on an executor thread, and may override
    :meth:`_batch_key` when only some items can share a batch.

    Args:
        name: Metric namespace (``<name>/batch_size_mean``, ...).
        max_batch: Largest batch.
        max_delay_s: Longest a request waits for its batch to fill.
        max_concurrency: Batches that may run at once, each on its own thread.
            Only raise it for a model whose batch call is thread-safe.
        device: The model's device, made current on the executor threads.
    """

    def __init__(
        self,
        *,
        name: str,
        max_batch: int,
        max_delay_s: float,
        max_concurrency: int = 1,
        device: str | torch.device | None = None,
    ) -> None:
        self.name = name
        self._executor = ModelExecutor(
            threads=max_concurrency, device=device, name=f"rehearsal-{name}"
        )
        self._batcher: AsyncBatcher[Item, Result] = AsyncBatcher(
            self._run_batch,
            max_batch=max_batch,
            max_delay_s=max_delay_s,
            max_concurrency=max_concurrency,
            key=self._batch_key,
        )
        self._timing: dict[str, float] = {}
        self._timing_lock = threading.Lock()

    async def _submit(self, item: Item) -> Result:
        return await self._batcher.submit(item)

    async def _run_batch(self, items: list[Item]) -> Sequence[Result]:
        return await self._executor.run(self._run_batch_blocking, items)

    def _run_batch_blocking(self, items: list[Item]) -> Sequence[Result]:
        raise NotImplementedError

    def _batch_key(self, item: Item) -> Hashable:
        """Items share a batch only with items of an equal key (any, here)."""
        del item
        return None

    def _add_timing(self, timing: Mapping[str, float]) -> None:
        """Add a model's own stage seconds and counts (called from executor
        threads); a key ending in ``_max`` keeps the largest value instead."""
        with self._timing_lock:
            for key, value in timing.items():
                if key.endswith("_max"):
                    self._timing[key] = max(
                        self._timing.get(key, float("-inf")), float(value)
                    )
                else:
                    self._timing[key] = self._timing.get(key, 0.0) + float(value)

    def take_metrics(self) -> dict[str, float]:
        """Batching totals and model stage seconds since the previous call,
        under ``perf/rollout/<service>/``; nothing when no batch ran since (a
        phase that did not use the service), so phases never overwrite each
        other's numbers."""
        prefix = f"perf/rollout/{self.name}"
        stats = self._batcher.take_stats()
        with self._timing_lock:
            timing, self._timing = self._timing, {}
        if not stats.batches and not timing:
            return {}
        metrics = stats.metrics(prefix)
        metrics.update({f"{prefix}/{key}": value for key, value in timing.items()})
        return metrics

    def close(self) -> None:
        """Stop the executor threads; the model itself stays as it is."""
        self._executor.close()
