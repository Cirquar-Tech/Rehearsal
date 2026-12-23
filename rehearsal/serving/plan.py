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

"""Physical groups and scoring routes after Ray has assigned both pools."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from rehearsal.ray.placement import Bundle, device_order


def validate_serving_placement(cfg: Any) -> None:
    """Reject unsupported deployment modes before the driver reserves devices."""
    from rehearsal.rewards import reward_spec
    from rehearsal.world_models import world_model_backend

    placement = cfg.rollout.placement
    width = placement.world_model_gpus_per_engine
    if type(width) is not int or width < 1:
        raise ValueError(
            "rollout.placement.world_model_gpus_per_engine must be a positive integer."
        )
    if width > 1 and not world_model_backend(cfg).supports_data_parallelism:
        raise ValueError(
            "The world model must declare supports_data_parallelism for multi-GPU engines."
        )
    mode, slots = placement.reward_mode, placement.reward_slots
    if mode not in ("colocate", "dedicated"):
        raise ValueError("rollout.placement.reward_mode must be colocate or dedicated.")
    if mode == "colocate":
        if slots is not None:
            raise ValueError(
                "rollout.placement.reward_slots only applies to dedicated reward servers."
            )
        return
    if reward_spec(cfg).srt is None or cfg.reward_model.server.urls is not None:
        raise ValueError(
            "Dedicated reward slots require managed SRT, not a local scorer or external URLs."
        )
    if (
        not isinstance(slots, Sequence)
        or not slots
        or any(type(i) is not int or i < 0 for i in slots)
        or len(set(slots)) != len(slots)
    ):
        raise ValueError(
            "rollout.placement.reward_slots needs distinct non-negative slots in dedicated mode."
        )
    width = cfg.reward_model.server.gpus_per_server
    if type(width) is not int or width < 1:
        raise ValueError(
            "reward_model.server.gpus_per_server must be a positive integer."
        )
    if len(slots) % width:
        raise ValueError(
            "The number of reward_slots must be a multiple of gpus_per_server."
        )


def device_groups(
    bundles: Sequence[Bundle], slots: Sequence[int], width: int, role: str
) -> tuple[tuple[int, ...], ...]:
    """Group physical slots by Ray node and sorted device, never across nodes."""
    nodes: dict[tuple[str, str], list[int]] = defaultdict(list)
    for slot in sorted(slots, key=lambda i: bundles[i].sort_key()):
        nodes[bundles[slot].node].append(slot)
    groups = []
    for node, members in nodes.items():
        if len(members) % width:
            raise ValueError(
                f"Node {node} has {len(members)} {role} GPUs, not a multiple of {width}."
            )
        groups.extend(
            tuple(members[i : i + width]) for i in range(0, len(members), width)
        )
    return tuple(groups)


def reward_server_groups(
    placements: Sequence[Mapping[str, str] | None], gpus: int
) -> list[list[int]]:
    """Worker indices of each reward server group, its first worker first.

    Count each physical device once, even when both roles run on it. The
    policy actors precede world-model actors, so they own shared devices.

    Args:
        placements: Each worker's ``node`` and ``gpus`` (its
            ``CUDA_VISIBLE_DEVICES``, one GPU).
        gpus: GPUs per server.
    """
    nodes: dict[str, list[int]] = defaultdict(list)
    seen = set()
    for index, placement in enumerate(placements):
        if placement is None:
            continue
        device = (placement["node"], placement["gpus"])
        if device not in seen:
            seen.add(device)
            nodes[device[0]].append(index)
    groups = []
    for node, members in sorted(nodes.items()):
        if len(members) % gpus:
            raise ValueError(
                f"Node {node} has {len(members)} rollout GPUs, not a multiple "
                f"of reward_model.server.gpus_per_server ({gpus})."
            )
        members.sort(key=lambda index: device_order(placements[index]["gpus"]))
        groups += [members[i : i + gpus] for i in range(0, len(members), gpus)]
    return groups


@dataclass(frozen=True)
class ServingPlan:
    """Actor indices count policy workers first, then WM workers.

    Only the first member of each node-local group starts a process. Routes
    reference those hosts, independently of which actor holds a GPU lease.
    """

    starts: tuple[tuple[str | None], ...]
    routes: tuple[tuple[int, ...], ...]

    @classmethod
    def for_srt(
        cls, placements: Sequence[Mapping[str, str]], policies: int, width: int
    ) -> ServingPlan:
        groups = reward_server_groups(placements, width)
        starts = [(None,)] * len(placements)
        routes = [[] for _ in range(policies)]

        def distance(rank: int, group: Sequence[int]) -> int:
            if rank in group:
                return 0
            return 1 if placements[rank]["node"] == placements[group[0]]["node"] else 2

        # Assign all servers before sharing one. Prefer local traffic over
        # global load balancing when nodes have different policy counts.
        for group in groups:
            host = group[0]
            starts[host] = (",".join(placements[i]["gpus"] for i in group),)
            rank = min(
                range(policies), key=lambda r: (distance(r, group), len(routes[r]))
            )
            routes[rank].append(host)
        for rank, route in enumerate(routes):
            if not route:
                group = min(groups, key=lambda g: distance(rank, g))
                route.append(group[0])
        return cls(tuple(starts), tuple(map(tuple, routes)))
