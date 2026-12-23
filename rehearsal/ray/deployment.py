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


"""Map training, policy and world-model processes to one reservation."""

from __future__ import annotations

import json
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import ray

from rehearsal.ray.actor_group import ActorGroup
from rehearsal.ray.placement import Bundle, Placement, create_placement
from rehearsal.ray.pool import RayWorkers, control
from rehearsal.serving.plan import device_groups, validate_serving_placement


@dataclass(frozen=True)
class Layout:
    """Indices into node/device-ordered bundles. Overlap means shared hardware."""

    trainers: tuple[int, ...]
    policy: tuple[int, ...]
    world_model: tuple[int, ...]
    reward: tuple[int, ...] = ()
    wm_width: int = 1
    reward_width: int = 1

    @property
    def policy_home(self) -> tuple[int, ...] | None:
        """Map physical slots to compact training ranks, skipping dedicated RM cards."""
        if not self.shared:
            return None
        ranks = {slot: rank for rank, slot in enumerate(self.trainers)}
        return tuple(ranks[slot] for slot in self.policy)

    def trainer_nodes(
        self, bundles: Sequence[Bundle]
    ) -> tuple[tuple[str, str], ...] | None:
        """Nodes in training rank order for balancing shared rollout inputs."""
        if not self.shared:
            return None
        return tuple(bundles[slot].node for slot in self.trainers)

    def engines(self, bundles: Sequence[Bundle]) -> tuple[tuple[int, ...], ...]:
        return device_groups(bundles, self.world_model, self.wm_width, "world-model")

    def reward_groups(self, bundles: Sequence[Bundle]) -> tuple[tuple[int, ...], ...]:
        return device_groups(bundles, self.reward, self.reward_width, "reward")

    def check_devices(self, bundles: Sequence[Bundle]) -> None:
        """Check the actual reservation before initializing even a trainer."""
        devices = [(b.node, device) for b in bundles for device in b.device_ids]
        if len(set(devices)) != len(devices):
            raise ValueError(
                "Ray returned duplicate physical devices in one reservation."
            )
        if (devices or self.reward or self.wm_width > 1) and any(
            len(b.device_ids) != 1 for b in bundles
        ):
            raise ValueError("Each deployment slot must own exactly one physical GPU.")
        self.engines(bundles)
        self.reward_groups(bundles)
        if not self.reward and self.reward_width > 1:
            device_groups(
                bundles,
                sorted(set(self.policy + self.world_model)),
                self.reward_width,
                "reward",
            )

    @property
    def slots(self) -> int:
        return len(set(self.trainers + self.policy + self.world_model + self.reward))

    @property
    def shared(self) -> bool:
        return bool(set(self.trainers) & set(self.policy))

    @property
    def inference_roles(self) -> int:
        return 2 if set(self.policy) & set(self.world_model) else 1

    def reserve(self, gpus: int, timeout_s: float) -> Placement:
        # The CPU-only Ray tests use one logical CPU per slot.
        resources = {"CPU": 1}
        if gpus:
            resources = {"CPU": self.inference_roles + int(self.shared), "GPU": 1}
        return create_placement(self.slots, bundle=resources, timeout_s=timeout_s)

    def routes(self, bundles: list[Bundle]) -> list[list[int]]:
        """Share every local engine, even when policy and WM occupy the same GPU."""
        nodes = [bundles[group[0]].node for group in self.engines(bundles)]
        routes = []
        for slot in self.policy:
            local = [
                rank for rank, node in enumerate(nodes) if node == bundles[slot].node
            ]
            routes.append(local or list(range(len(nodes))))
        # Keep WM-only nodes reachable even if all policies have local engines.
        used = {rank for route in routes for rank in route}
        for rank in range(len(nodes)):
            if rank not in used:
                min(routes, key=len).append(rank)
        return routes


def layout(cfg: Any, gpus: int, *, training: bool, colocated: bool = False) -> Layout:
    """Resolve optional rollout slot lists before reserving any cluster resources."""
    rollout = cfg.rollout
    placement = rollout.placement
    if placement.timeout_seconds <= 0:
        raise ValueError("rollout.placement.timeout_seconds must be positive.")
    replay = training and bool(rollout.load_dir)
    if replay:
        reward = ()
    else:
        from rehearsal.embodiment_config import EmbodimentConfigs
        from rehearsal.rewards import reward_spec

        first = EmbodimentConfigs(cfg).first
        validate_serving_placement(first)
        reward = tuple(sorted(placement.reward_slots or ()))
        reward_width = 1
        if (
            "reward_model" in first
            and reward_spec(first).srt is not None
            and first.reward_model.server.urls is None
        ):
            reward_width = int(first.reward_model.server.gpus_per_server)
    available = gpus - len(reward)
    ranks = (
        int(cfg.actor.ranks if cfg.actor.ranks is not None else available)
        if training
        else 0
    )
    if training and ranks < 1:
        raise ValueError("No training devices. Set actor.ranks.")
    if replay:
        if gpus and ranks > gpus:
            raise ValueError(f"Requested {ranks} GPU slots but Ray has {gpus}.")
        return Layout(tuple(range(ranks)), (), ())
    shared = training and colocated
    if training and not shared and cfg.weight_syncer.type == "cuda_ipc":
        raise ValueError("cuda_ipc requires rollout.colocated=true.")
    if placement.policy is None and placement.world_model is None:
        default = ranks if shared else available - ranks
        count = int(rollout.workers if rollout.workers is not None else default)
        if count < 1:
            raise ValueError("No rollout devices. Set rollout.workers and actor.ranks.")
        policy = wm = tuple(range(count))
    else:
        for role in ("policy", "world_model"):
            slots = placement[role]
            if (
                not slots
                or any(type(i) is not int or i < 0 for i in slots)
                or len(set(slots)) != len(slots)
            ):
                raise ValueError(
                    f"rollout.placement.{role} needs distinct non-negative slots."
                )
        policy, wm = tuple(placement.policy), tuple(placement.world_model)
        if rollout.workers is not None and rollout.workers != len(policy):
            raise ValueError("rollout.workers must match rollout.placement.policy.")
        count = len(set(policy + wm))
        if set(policy + wm) != set(range(count)):
            raise ValueError(
                "Rollout slot numbers must cover a contiguous range starting at 0."
            )
    if shared and count != ranks:
        raise ValueError(f"Sharing GPUs needs {ranks} rollout slots, got {count}.")
    offset = 0 if shared else ranks
    total = offset + count + len(reward)
    if gpus and total > gpus:
        raise ValueError(f"Requested {total} GPU slots but Ray has {gpus}.")
    if reward and (not gpus or reward[-1] >= total):
        raise ValueError(
            f"reward_slots must refer to GPUs in the {total}-slot reservation."
        )
    if len(wm) % placement.world_model_gpus_per_engine:
        raise ValueError(
            "The number of WM slots must be a multiple of world_model_gpus_per_engine."
        )
    regular = tuple(slot for slot in range(total) if slot not in reward)
    return Layout(
        regular[:ranks],
        tuple(regular[i + offset] for i in policy),
        tuple(regular[i + offset] for i in wm),
        reward,
        placement.world_model_gpus_per_engine,
        reward_width,
    )


def rollout_groups(
    cfg: Any, models: str, plan: Layout, placement: Placement, groups: list[ActorGroup]
):
    """Create each required pool, registering it immediately for cleanup."""
    from rehearsal.rollout.manager import RolloutManager
    from rehearsal.rollout.models import RewardController
    from rehearsal.rollout.worker import RolloutWorker
    from rehearsal.rollout.world_model_worker import WorldModelWorker

    gpu = bool(placement.bundles[0].device_ids)
    share = (0.5 if plan.shared else 1.0) / plan.inference_roles

    def build(cls, slots, engines=None):
        devices = (
            None
            if engines is None
            else [
                tuple(
                    device
                    for slot in members
                    for device in placement.bundles[slot].device_ids
                )
                for members in engines
            ]
        )
        group = ActorGroup(
            ray.remote(cls),
            placement,
            [placement.bundles[i] for i in slots],
            num_gpus=(1 if cls is RewardController else share) if gpu else 0,
            engine_devices=devices,
            num_cpus=1 if gpu else share,
            args=(cfg,),
            kwargs={"models": models},
        )
        groups.append(group)
        return RayWorkers(group)

    engines = plan.engines(placement.bundles)
    dedicated = plan.reward_groups(placement.bundles)
    policy = build(RolloutWorker, plan.policy)
    wm = build(WorldModelWorker, [group[0] for group in engines], engines)
    controllers = (
        build(RewardController, [group[0] for group in dedicated], dedicated)
        if dedicated
        else None
    )
    return RolloutManager(
        cfg,
        policy,
        world_models=wm,
        routes=plan.routes(placement.bundles),
        reward_controllers=controllers,
        rollout_gpus=len(set(plan.policy + plan.world_model + plan.reward))
        if gpu
        else None,
    )


def write_deployment(
    cfg: Any,
    plan: Layout,
    placement: Placement,
    manager: Any,
    trainers: RayWorkers | None = None,
    *,
    phase: str,
) -> None:
    """Snapshot reserved slots and actual processes before and after a run."""
    rows = [
        {
            "slot": slot,
            "bundle": bundle.index,
            "node": bundle.node_id,
            "ip": bundle.node_ip,
            "devices": bundle.device_ids,
        }
        for slot, bundle in enumerate(placement.bundles)
    ]
    if trainers is not None:
        processes = control(
            [(trainers, "deployment", [()] * len(trainers))],
            timeout=cfg.rollout.transition_timeout_s,
        )
        for slot, process in zip(plan.trainers, processes, strict=True):
            rows[slot]["trainer"] = process
    for rank, slot in enumerate(plan.policy):
        rows[slot]["policy"] = rank
    for rank, group in enumerate(plan.engines(placement.bundles)):
        for replica, slot in enumerate(group):
            rows[slot].update(world_engine=rank, replica=replica)
    for rank, group in enumerate(plan.reward_groups(placement.bundles)):
        for slot in group:
            rows[slot]["reward_controller"] = rank
    report = {"phase": phase, "slots": rows}
    if manager is not None:
        report.update(manager.deployment())
    directory = Path(str(cfg.runner.logger.log_path))
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / "deployment.json.tmp"
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(directory / "deployment.json")


def close_deployment(
    manager: Any, groups: Sequence[ActorGroup], placement: Placement | None
) -> None:
    """Always release the reservation and Ray session, even if one host fails."""
    with ExitStack() as close:
        close.callback(ray.shutdown)
        if placement is not None:
            close.callback(placement.remove)
        for group in groups:
            close.callback(group.kill)
        if manager is not None:
            close.callback(manager.shutdown)
