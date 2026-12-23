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

"""A group of Ray actors, one per bundle, that form one torch.distributed job.

Each actor gets the standard ``torch.distributed`` environment (``RANK``,
``WORLD_SIZE``, ``LOCAL_RANK``, ``LOCAL_WORLD_SIZE``, ``MASTER_ADDR``,
``MASTER_PORT``) through its runtime environment, so the actor can call
``torch.distributed.init_process_group()`` with the ``env://`` method and
nothing framework-specific. The master is rank 0's node; its port is picked
on that node before any actor starts, outside the range the kernel allocates
from, so nothing takes it by chance before rank 0 binds it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from typing import Any

import ray

from rehearsal.ray.placement import Bundle, Placement
from rehearsal.utils.ports import reserve_port


@ray.remote(num_cpus=0)
def _free_port() -> int:
    return reserve_port()


def local_ranks(bundles: Sequence[Bundle]) -> list[tuple[int, int]]:
    """Each rank's ``(LOCAL_RANK, LOCAL_WORLD_SIZE)``: its place among the
    ranks on its Ray node, and how many those are."""
    nodes: dict[tuple[str, str], list[int]] = {}
    for rank, bundle in enumerate(bundles):
        nodes.setdefault(bundle.node, []).append(rank)
    return [
        (nodes[bundle.node].index(rank), len(nodes[bundle.node]))
        for rank, bundle in enumerate(bundles)
    ]


class ActorGroup:
    """``len(bundles)`` actors of ``actor_cls``, rank ``i`` on ``bundles[i]``.

    Args:
        actor_cls: A ``ray.remote`` actor class.
        placement: The run's placement.
        bundles: The bundles this group occupies, in rank order.
        num_gpus: GPU share of each actor in its bundle (fractional when
            roles share a GPU).
        num_cpus: CPU share of each actor.
        env: Extra environment variables for every actor.
        engine_devices: Reserved groups, one per engine controller. Each actor
            is scheduled on its group's first bundle and owns the full group.
        args, kwargs: Constructor arguments of every actor.
    """

    def __init__(
        self,
        actor_cls: Any,
        placement: Placement,
        bundles: Sequence[Bundle],
        *,
        num_gpus: float = 0.0,
        num_cpus: float = 1.0,
        env: Mapping[str, str] | None = None,
        engine_devices: Sequence[tuple[str, ...]] | None = None,
        args: Sequence[Any] = (),
        kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        if not bundles:
            raise ValueError("An actor group needs at least one bundle.")
        if engine_devices is not None and len(engine_devices) != len(bundles):
            raise ValueError("Expected one device group per engine.")
        self.bundles = list(bundles)
        master = self.bundles[0]
        port = ray.get(
            _free_port.options(
                scheduling_strategy=placement.scheduling(master)
            ).remote()
        )
        local = local_ranks(self.bundles)
        self.actors = []
        try:
            for rank, bundle in enumerate(self.bundles):
                env_vars = {
                    **dict(env or {}),
                    "RANK": str(rank),
                    "WORLD_SIZE": str(len(self.bundles)),
                    "LOCAL_RANK": str(local[rank][0]),
                    "LOCAL_WORLD_SIZE": str(local[rank][1]),
                    "MASTER_ADDR": master.node_ip,
                    "MASTER_PORT": str(port),
                }
                if engine_devices is not None:
                    env_vars["REHEARSAL_ENGINE_DEVICES"] = ",".join(
                        engine_devices[rank]
                    )
                self.actors.append(
                    actor_cls.options(
                        num_gpus=num_gpus,
                        num_cpus=num_cpus,
                        scheduling_strategy=placement.scheduling(bundle),
                        runtime_env={"env_vars": env_vars},
                    ).remote(*args, **dict(kwargs or {}))
                )
        except BaseException:
            self.kill()
            raise

    def __len__(self) -> int:
        return len(self.actors)

    def call(self, method: str, *args: Any, **kwargs: Any) -> list[ray.ObjectRef]:
        """Call ``method`` with the same arguments on every rank."""
        return [getattr(actor, method).remote(*args, **kwargs) for actor in self.actors]

    def call_each(
        self, method: str, per_rank: Sequence[tuple[Sequence[Any], Mapping[str, Any]]]
    ) -> list[ray.ObjectRef]:
        """Call ``method`` with rank ``i`` receiving ``per_rank[i]`` (args, kwargs)."""
        if len(per_rank) != len(self.actors):
            raise ValueError(
                f"{len(per_rank)} argument sets for {len(self.actors)} ranks."
            )
        return [
            getattr(actor, method).remote(*args, **dict(kwargs))
            for actor, (args, kwargs) in zip(self.actors, per_rank)
        ]

    def kill(self) -> None:
        with ExitStack() as close:
            for actor in self.actors:
                close.callback(ray.kill, actor)
            self.actors = []
