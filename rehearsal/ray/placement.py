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

"""One placement group for a run, its bundles ordered by node and device.

The run reserves all its GPUs (or, for CPU-only tests, CPUs) as one ``PACK``
placement group, then hands contiguous slices of the ordered bundles to its
roles (trainer, rollout, reward). Ray numbers bundles in no particular
order, so each bundle is probed for the node and accelerator it landed on and
the bundles are sorted by node address, then Ray node, then device id.
Consecutive bundles are therefore consecutive devices of one node, which is
what local ranks and colocation assume. Two allocations on one host are two
Ray nodes with one address, each numbering its devices from zero, so the
address alone does not tell them apart.
"""

from __future__ import annotations

import ipaddress
import time
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any

import ray
from ray.util.placement_group import (
    PlacementGroup,
    placement_group,
    remove_placement_group,
)
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

from rehearsal.utils.logging import get_logger


def device_order(device: str) -> tuple[int, int | str]:
    """Ray reports accelerator indices or GPU/MIG UUIDs."""
    return (0, int(device)) if device.isdecimal() else (1, device)


@dataclass(frozen=True)
class Bundle:
    """One reserved bundle and where it landed."""

    index: int
    node_ip: str
    device_ids: tuple[str, ...]
    node_id: str = ""

    @property
    def node(self) -> tuple[str, str]:
        """The Ray node the bundle is on."""
        return (self.node_ip, self.node_id)

    def sort_key(self) -> tuple[Any, ...]:
        address = ipaddress.ip_address(self.node_ip)
        devices = tuple(device_order(device) for device in self.device_ids)
        return (address.version, int(address), self.node_id, devices, self.index)


@dataclass
class Placement:
    """A placement group with its bundles in node/device order."""

    group: PlacementGroup
    bundles: list[Bundle]

    def scheduling(self, bundle: Bundle) -> PlacementGroupSchedulingStrategy:
        """Scheduling strategy that pins an actor to ``bundle``."""
        return PlacementGroupSchedulingStrategy(
            placement_group=self.group, placement_group_bundle_index=bundle.index
        )

    def remove(self) -> None:
        remove_placement_group(self.group)


@ray.remote(num_cpus=0)
class _BundleProbe:
    def where(self) -> tuple[str, str, list[str]]:
        context = ray.get_runtime_context()
        devices = context.get_accelerator_ids().get("GPU", [])
        return (
            ray.util.get_node_ip_address(),
            context.get_node_id(),
            [str(device) for device in devices],
        )


def create_placement(
    num_bundles: int,
    *,
    bundle: Mapping[str, float],
    log_interval_s: float = 30.0,
    timeout_s: float | None = None,
) -> Placement:
    """Reserve ``num_bundles`` bundles in one ``PACK`` group and order them.

    Waits until Ray can place the whole group, logging the cluster's free
    resources every ``log_interval_s`` seconds, so a group that does not fit
    is visible rather than silent.

    Args:
        num_bundles: Bundles to reserve, one per actor slot.
        bundle: Resources of each bundle, for example ``{"GPU": 1, "CPU": 1}``.
        log_interval_s: How often to report while waiting.
        timeout_s: Maximum reservation time, or no deadline.
    """
    if num_bundles < 1:
        raise ValueError("A placement needs at least one bundle.")
    group = placement_group([dict(bundle)] * num_bundles, strategy="PACK")
    try:
        ready = group.ready()
        started = time.monotonic()
        while True:
            wait = log_interval_s
            if timeout_s is not None:
                left = timeout_s - (time.monotonic() - started)
                if left <= 0:
                    raise TimeoutError(
                        f"Ray could not reserve {num_bundles} x {dict(bundle)} "
                        f"within {timeout_s}s. Available: {ray.available_resources()}."
                    )
                wait = min(wait, left)
            if ray.wait([ready], timeout=wait)[0]:
                break
            get_logger().info(
                "Waiting %.0fs for %d bundles of %s; Ray reports %s available.",
                time.monotonic() - started,
                num_bundles,
                dict(bundle),
                ray.available_resources(),
            )
        uses_gpus = bundle.get("GPU", 0) > 0
        with ExitStack() as close:
            probes = []
            for index in range(num_bundles):
                probe = _BundleProbe.options(
                    num_gpus=0.01 if uses_gpus else 0,
                    scheduling_strategy=PlacementGroupSchedulingStrategy(
                        placement_group=group, placement_group_bundle_index=index
                    ),
                ).remote()
                close.callback(ray.kill, probe)
                probes.append(probe)
            remaining = (
                None
                if timeout_s is None
                else max(0.0, timeout_s - (time.monotonic() - started))
            )
            locations = ray.get(
                [probe.where.remote() for probe in probes], timeout=remaining
            )
        bundles = [
            Bundle(index=index, node_ip=ip, device_ids=tuple(devices), node_id=node)
            for index, (ip, node, devices) in enumerate(locations)
        ]
        return Placement(group=group, bundles=sorted(bundles, key=Bundle.sort_key))
    except BaseException:
        remove_placement_group(group)
        raise
