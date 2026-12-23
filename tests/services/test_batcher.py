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

import asyncio
import threading
import time

import pytest
import torch

from rehearsal.services.batcher import AsyncBatcher
from rehearsal.services.executor import ModelExecutor


class Recorder:
    def __init__(self, delay_s: float = 0.0, fail_on: int | None = None) -> None:
        self.batches: list[list[int]] = []
        self.delay_s = delay_s
        self.fail_on = fail_on
        self.active = 0
        self.max_active = 0

    async def __call__(self, items: list[int]) -> list[int]:
        self.batches.append(list(items))
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            await asyncio.sleep(self.delay_s)
            if self.fail_on is not None and self.fail_on in items:
                raise ValueError(f"bad item {self.fail_on}")
            return [item * 10 for item in items]
        finally:
            self.active -= 1


def test_a_full_batch_leaves_without_waiting():
    recorder = Recorder()

    async def main():
        batcher = AsyncBatcher(recorder, max_batch=3, max_delay_s=30.0)
        started = time.perf_counter()
        results = await asyncio.gather(*(batcher.submit(i) for i in range(3)))
        return results, time.perf_counter() - started

    results, elapsed = asyncio.run(main())
    assert results == [0, 10, 20]
    assert recorder.batches == [[0, 1, 2]]
    assert elapsed < 5.0


def test_a_partial_batch_leaves_after_the_delay():
    recorder = Recorder()

    async def main():
        batcher = AsyncBatcher(recorder, max_batch=8, max_delay_s=0.05)
        return await asyncio.gather(batcher.submit(1), batcher.submit(2))

    assert asyncio.run(main()) == [10, 20]
    assert recorder.batches == [[1, 2]]


def test_requests_of_different_keys_never_share_a_batch():
    recorder = Recorder()

    async def main():
        batcher = AsyncBatcher(
            recorder, max_batch=2, max_delay_s=30.0, key=lambda item: item % 2
        )
        return await asyncio.gather(*(batcher.submit(i) for i in range(4)))

    assert asyncio.run(main()) == [0, 10, 20, 30]
    assert recorder.batches == [[0, 2], [1, 3]]


def test_each_key_leaves_when_full_or_after_its_own_delay():
    recorder = Recorder()

    async def main():
        batcher = AsyncBatcher(
            recorder, max_batch=2, max_delay_s=0.2, key=lambda item: item >= 10
        )
        alone = asyncio.ensure_future(batcher.submit(0))
        await asyncio.sleep(0)
        # A newer key with a full batch does not wait for the older key.
        full = await asyncio.gather(batcher.submit(10), batcher.submit(11))
        return full, await alone

    assert asyncio.run(main()) == ([100, 110], 0)
    assert recorder.batches == [[10, 11], [0]]


def test_requests_accumulate_while_every_slot_is_busy():
    recorder = Recorder(delay_s=0.05)

    async def main():
        batcher = AsyncBatcher(recorder, max_batch=4, max_delay_s=0.0)
        first = asyncio.ensure_future(batcher.submit(0))
        await asyncio.sleep(0.01)  # the first batch is running
        rest = [asyncio.ensure_future(batcher.submit(i)) for i in range(1, 6)]
        return [await first, *await asyncio.gather(*rest)], batcher.take_stats()

    results, stats = asyncio.run(main())
    assert results == [0, 10, 20, 30, 40, 50]
    assert recorder.batches == [[0], [1, 2, 3, 4], [5]]
    assert recorder.max_active == 1
    assert (stats.batches, stats.items, stats.max_batch) == (3, 6, 4)
    assert stats.busy_s > 0.1


def test_batches_run_concurrently_up_to_the_limit():
    recorder = Recorder(delay_s=0.05)

    async def main():
        batcher = AsyncBatcher(
            recorder, max_batch=1, max_delay_s=0.0, max_concurrency=2
        )
        return await asyncio.gather(*(batcher.submit(i) for i in range(5)))

    assert asyncio.run(main()) == [0, 10, 20, 30, 40]
    assert recorder.max_active == 2
    assert len(recorder.batches) == 5


def test_a_failed_batch_fails_only_its_own_requests():
    recorder = Recorder(fail_on=1)

    async def main():
        batcher = AsyncBatcher(recorder, max_batch=2, max_delay_s=30.0)
        first = await asyncio.gather(
            batcher.submit(0), batcher.submit(1), return_exceptions=True
        )
        second = await asyncio.gather(batcher.submit(2), batcher.submit(3))
        return first, second

    first, second = asyncio.run(main())
    assert all(isinstance(result, ValueError) for result in first)
    assert second == [20, 30]


def test_a_batch_must_return_one_result_per_item():
    async def short(items):
        return items[:-1]

    async def main():
        batcher = AsyncBatcher(short, max_batch=2, max_delay_s=30.0)
        return await asyncio.gather(
            batcher.submit(0), batcher.submit(1), return_exceptions=True
        )

    results = asyncio.run(main())
    assert all(isinstance(result, RuntimeError) for result in results)


def test_batcher_limits_must_be_positive():
    with pytest.raises(ValueError):
        AsyncBatcher(Recorder(), max_batch=0, max_delay_s=0.0)
    with pytest.raises(ValueError):
        AsyncBatcher(Recorder(), max_batch=1, max_delay_s=0.0, max_concurrency=0)


def test_stats_report_batch_sizes_and_reset():
    recorder = Recorder()

    async def main():
        batcher = AsyncBatcher(recorder, max_batch=2, max_delay_s=30.0)
        await asyncio.gather(*(batcher.submit(i) for i in range(4)))
        return batcher.take_stats(), batcher.take_stats()

    stats, empty = asyncio.run(main())
    metrics = stats.metrics("policy")
    assert metrics["policy/batches"] == 2.0
    assert metrics["policy/items"] == 4.0
    assert metrics["policy/batch_size_mean"] == 2.0
    assert metrics["policy/batch_size_max"] == 2.0
    assert empty.items == 0


def test_executor_runs_calls_on_its_threads_without_grad():
    executor = ModelExecutor(threads=1, name="probe")

    def probe():
        return threading.current_thread().name, torch.is_grad_enabled()

    async def main():
        return await executor.run(probe)

    try:
        name, grad = asyncio.run(main())
    finally:
        executor.close()
    assert name.startswith("probe")
    assert grad is False
