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

"""Group concurrent single-item requests into calls of a batch function.

Each imagined branch is a coroutine that asks a service for one item at a
time (an action chunk, a world-model step, a reward). An :class:`AsyncBatcher`
collects those requests and runs them as batches: a batch leaves when it is
full, or when its oldest request has waited ``max_delay_s``. At most
``max_concurrency`` batches run at once; while all slots are busy, requests
keep accumulating, so a freed slot takes the largest batch available.

With a ``key``, a batch holds requests of one key only: branches at different
points of their episodes may carry observations a batch cannot join (the
dataset's first frame and the world model's frames can differ in size).
Requests of each key are batched as above, oldest key first.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Hashable, Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

Item = TypeVar("Item")
Result = TypeVar("Result")


@dataclass
class BatcherStats:
    """Totals since the last :meth:`AsyncBatcher.take_stats`."""

    batches: int = 0
    items: int = 0
    max_batch: int = 0
    #: Seconds with at least one batch running.
    busy_s: float = 0.0
    #: Summed seconds requests waited before their batch started.
    queue_wait_s: float = 0.0

    def metrics(self, prefix: str) -> dict[str, float]:
        batches = max(self.batches, 1)
        return {
            f"{prefix}/batches": float(self.batches),
            f"{prefix}/items": float(self.items),
            f"{prefix}/batch_size_mean": self.items / batches,
            f"{prefix}/batch_size_max": float(self.max_batch),
            f"{prefix}/busy_time": self.busy_s,
            f"{prefix}/queue_wait_time_mean": self.queue_wait_s / max(self.items, 1),
        }


class AsyncBatcher(Generic[Item, Result]):
    """Batch requests from coroutines on one event loop.

    Args:
        run_batch: Coroutine function turning a batch of items into one
            result per item, in order.
        max_batch: Largest batch.
        max_delay_s: Longest a request waits for its batch to fill.
        max_concurrency: Batches that may run at once.
        key: Maps a request to what its batch-mates must share; ``None``
            batches any requests together.
    """

    def __init__(
        self,
        run_batch: Callable[[list[Item]], Awaitable[Sequence[Result]]],
        *,
        max_batch: int,
        max_delay_s: float,
        max_concurrency: int = 1,
        key: Callable[[Item], Hashable] | None = None,
    ) -> None:
        if max_batch < 1 or max_concurrency < 1 or max_delay_s < 0:
            raise ValueError("Batcher limits must be positive.")
        self._run_batch = run_batch
        self.max_batch = int(max_batch)
        self.max_delay_s = float(max_delay_s)
        self.max_concurrency = int(max_concurrency)
        self._key = key
        #: (item, future, queued at, key), oldest first.
        self._pending: list[tuple[Item, asyncio.Future, float, Hashable]] = []
        self._running = 0
        self._timer: asyncio.TimerHandle | None = None
        self._busy_since: float | None = None
        self._stats = BatcherStats()
        # The loop keeps only weak references to tasks.
        self._tasks: set[asyncio.Task] = set()

    async def submit(self, item: Item) -> Result:
        """The item's result, once its batch has run."""
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        key = None if self._key is None else self._key(item)
        self._pending.append((item, future, time.perf_counter(), key))
        self._dispatch()
        return await future

    def take_stats(self) -> BatcherStats:
        """Totals since the previous call."""
        stats, self._stats = self._stats, BatcherStats()
        if self._busy_since is not None:
            now = time.perf_counter()
            stats.busy_s += now - self._busy_since
            self._busy_since = now
        return stats

    def _due_batch(self) -> list[int] | None:
        """Pending positions of the next batch to start, if one is due: the
        first key, oldest first, that has a full batch or a request that has
        waited ``max_delay_s``."""
        groups: dict[Hashable, list[int]] = {}
        for index, entry in enumerate(self._pending):
            groups.setdefault(entry[3], []).append(index)
        now = time.perf_counter()
        for indices in groups.values():
            waited = now - self._pending[indices[0]][2]
            if len(indices) >= self.max_batch or waited >= self.max_delay_s:
                return indices[: self.max_batch]
        return None

    def _dispatch(self) -> None:
        """Start every batch that is due while a slot is free."""
        loop = asyncio.get_running_loop()
        while self._pending and self._running < self.max_concurrency:
            indices = self._due_batch()
            if indices is None:
                break
            chosen = set(indices)
            batch = [self._pending[index][:3] for index in indices]
            self._pending = [
                entry
                for index, entry in enumerate(self._pending)
                if index not in chosen
            ]
            self._running += 1
            if self._busy_since is None:
                self._busy_since = time.perf_counter()
            task = loop.create_task(self._run(batch))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if self._pending and self._running < self.max_concurrency:
            waited = time.perf_counter() - self._pending[0][2]
            self._timer = loop.call_later(
                max(self.max_delay_s - waited, 0.0), self._dispatch
            )

    async def _run(self, batch: list[tuple[Item, asyncio.Future, float]]) -> None:
        started = time.perf_counter()
        stats = self._stats
        stats.batches += 1
        stats.items += len(batch)
        stats.max_batch = max(stats.max_batch, len(batch))
        stats.queue_wait_s += sum(started - queued for _, _, queued in batch)
        try:
            results = await self._run_batch([item for item, _, _ in batch])
            if len(results) != len(batch):
                raise RuntimeError(
                    f"A batch of {len(batch)} returned {len(results)} results."
                )
        except BaseException as error:
            for _, future, _ in batch:
                if not future.done():
                    future.set_exception(error)
            if not isinstance(error, Exception):
                raise
        else:
            for (_, future, _), result in zip(batch, results, strict=True):
                if not future.done():
                    future.set_result(result)
        finally:
            self._running -= 1
            if self._running == 0 and self._busy_since is not None:
                self._stats.busy_s += time.perf_counter() - self._busy_since
                self._busy_since = None
            self._dispatch()
