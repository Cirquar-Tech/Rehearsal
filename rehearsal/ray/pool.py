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

"""One way for the driver to call a group of workers and wait for all of them.

The rollout manager and the weight sync drive trainer ranks and rollout
workers through a :class:`WorkerPool`: Ray actors in a run
(:class:`RayWorkers`), plain objects in process for tests and debugging
(:class:`LocalWorkers`).

Bulk data that one worker makes and another consumes does not pass through
the driver: the producer :func:`hold`-s it and returns the handle, the driver
forwards handles, and the consumer :func:`fetch`-es the values. Another
transport (RDMA, shared storage) would replace these two functions.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol


def hold(value: Any) -> Any:
    """A handle to ``value`` that leaves the value where it was made.

    In a Ray process the value goes into this node's object store and the
    handle is its reference, so whoever forwards the handle never receives
    the value; outside Ray the handle is the value itself.
    """
    import ray

    return ray.put(value) if ray.is_initialized() else value


def fetch(handles: Sequence[Any]) -> list[Any]:
    """The values behind :func:`hold` handles, in order; the Ray references
    among them are fetched together."""
    import ray

    values = list(handles)
    refs = [i for i, handle in enumerate(values) if isinstance(handle, ray.ObjectRef)]
    if refs:
        for index, value in zip(refs, ray.get([values[i] for i in refs]), strict=True):
            values[index] = value
    return values


class WorkerPool(Protocol):
    """Calls a method on every worker and waits for all of them."""

    def __len__(self) -> int: ...

    def each(self, method: str, per_worker: Sequence[tuple[Any, ...]]) -> list[Any]:
        """Call ``method`` on worker ``i`` with ``per_worker[i]``; results in order."""
        ...

    def share(self, value: Any) -> Any:
        """``value`` as one argument for every worker of an :meth:`each` call."""
        ...


class LocalWorkers:
    """Workers in this process (tests, debugging)."""

    def __init__(self, workers: Sequence[Any]) -> None:
        self.workers = list(workers)

    def __len__(self) -> int:
        return len(self.workers)

    def each(self, method: str, per_worker: Sequence[tuple[Any, ...]]) -> list[Any]:
        return [
            getattr(worker, method)(*args)
            for worker, args in zip(self.workers, per_worker, strict=True)
        ]

    def share(self, value: Any) -> Any:
        return value


class RayWorkers:
    """Workers as the Ray actors of an :class:`~rehearsal.ray.actor_group.ActorGroup`."""

    def __init__(self, group: Any) -> None:
        self.group = group

    def __len__(self) -> int:
        return len(self.group)

    def each(self, method: str, per_worker: Sequence[tuple[Any, ...]]) -> list[Any]:
        import ray

        return ray.get(
            self.group.call_each(method, [(args, {}) for args in per_worker])
        )

    def share(self, value: Any) -> Any:
        """Put ``value`` in the object store once; pass the reference to
        :meth:`each` and every actor receives the value."""
        import ray

        return ray.put(value)


def control(
    batches: Sequence[tuple[WorkerPool, str, Sequence[tuple]]], *, timeout: float
) -> list[Any]:
    """Submit lifecycle calls to both pools and wait at one bounded barrier.

    No control operation is retried after a timeout. A worker may still be
    blocking in native engine startup or release. Terminate the affected Ray
    pools and fail the run before reusing their devices. In-process tests run
    synchronously and have no actors to terminate.
    """
    results = []
    refs = []
    positions = []
    groups = set()
    for pool, method, args in batches:
        if isinstance(pool, RayWorkers):
            groups.add(pool.group)
            positions.extend(range(len(results), len(results) + len(args)))
            results.extend([None] * len(args))
            refs.extend(pool.group.call_each(method, [(a, {}) for a in args]))
        else:
            results.extend(pool.each(method, args))
    if not refs:
        return results
    import ray

    try:
        for index, value in zip(
            positions, ray.get(refs, timeout=max(0.0, timeout)), strict=True
        ):
            results[index] = value
        return results
    except ray.exceptions.GetTimeoutError as exc:
        for group in groups:
            group.kill()
        names = ", ".join(method for _, method, _ in batches)
        raise TimeoutError(f"Rollout {names} timed out.") from exc
