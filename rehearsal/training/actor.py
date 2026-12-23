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

"""One training rank: a policy in the training engine, driven by step plans.

``TrainActor`` is a plain class; an :class:`~rehearsal.ray.actor_group.ActorGroup`
runs one per GPU (``ray.remote(TrainActor)``) with the ``env://`` variables
set, and tests run it under ``torch.multiprocessing``. The driver hands every
rank its plan (:class:`~rehearsal.training.batch.RankPlan`) and handles to its rows'
policy inputs, which the rank fetches from the rollout workers that hold them
and stacks into its micro-batches (``[step][micro]``); a step ends with one
optimizer step.

Old log-probabilities come from the rollout. Before the update's first
optimizer step the policy is still the rollout policy, so the first step's
ratio statistics are reported under ``train/rollout_*`` as the train/rollout
mismatch, at no extra cost. The algorithm's objective computes the loss
for each micro-batch.
"""

from __future__ import annotations

import os
import time
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from omegaconf import OmegaConf

from rehearsal.policies import get_policy_backend
from rehearsal.ray.pool import fetch
from rehearsal.training.batch import RankPlan
from rehearsal.training.fsdp import SHARDINGS, Fsdp2Engine, OptimConfig, Sharding
from rehearsal.training.functions import resolve_function
from rehearsal.training.objective import MicroBatch, ObjectiveSettings, finish_metrics
from rehearsal.training.weight_sync import WeightBucket, WeightSender
from rehearsal.utils.seeding import seed_process

#: Step metrics reported again for the update's first step, before any update.
_MISMATCH = {
    "train/approx_kl": "train/rollout_approx_kl",
    "train/ratio_abs": "train/rollout_ratio_abs",
    "train/clip_fraction": "train/rollout_clip_fraction",
}


@dataclass
class TrainerSpec:
    """Everything a rank needs to build its trainer.

    Attributes:
        backend: Policy backend name or import path (``actor.model.model_type``).
        model_cfg: The backend's model config (``actor.model``).
        embodiments: Sorted robot names for training metrics.
        optim: Optimizer settings.
        loss: Settings for the training objective.
        gradient_checkpointing: Recompute activations in the backward.
        reshard_after_forward: Free gathered parameters after each unit's
            forward (memory) or keep them for its backward (speed).
        sharding: ``full_shard`` (FSDP2) or ``no_shard`` (a replica per rank,
            gradients averaged once per step); see :mod:`rehearsal.training.fsdp`.
        seed: Seed of model construction and dropout.
        float32_matmul_precision: ``torch.set_float32_matmul_precision``.
        timeout_minutes: Collective timeout.
    """

    backend: str
    model_cfg: Any
    embodiments: tuple[str, ...]
    optim: OptimConfig
    loss: ObjectiveSettings
    gradient_checkpointing: bool
    reshard_after_forward: bool
    sharding: Sharding
    seed: int
    float32_matmul_precision: str
    timeout_minutes: int = 30


def trainer_spec(
    cfg: Any, *, algorithm_cfg: dict[str, Any] | None = None
) -> TrainerSpec:
    """Build the trainer settings for a policy serving all robots in the recipe."""
    from rehearsal.embodiment_config import EmbodimentConfigs, policy_model_cfg

    robots = EmbodimentConfigs(cfg)
    model_cfg = policy_model_cfg(robots)
    model_type = str(model_cfg.model_type)
    backend = get_policy_backend(model_type)
    if algorithm_cfg is None:
        algorithm_cfg = OmegaConf.to_container(cfg.algorithm, resolve=True)
    critic = backend.spec(robots.first).has_value_head
    objective = resolve_function(algorithm_cfg["objective"], kind="algorithm.objective")
    optim = cfg.actor.optim
    fsdp = cfg.actor.fsdp_config
    return TrainerSpec(
        backend=model_type,
        model_cfg=model_cfg,
        embodiments=robots.names,
        optim=OptimConfig(
            groups=backend.optimizer_groups(model_cfg, optim, with_critic=critic),
            betas=(float(optim.adam_beta1), float(optim.adam_beta2)),
            eps=float(optim.adam_eps),
            weight_decay=float(optim.weight_decay),
            clip_grad=float(optim.clip_grad),
        ),
        loss=objective.settings(algorithm_cfg, critic=critic),
        gradient_checkpointing=bool(fsdp.gradient_checkpointing),
        reshard_after_forward=bool(fsdp.reshard_after_forward),
        sharding=_sharding(fsdp.sharding_strategy),
        seed=int(cfg.actor.seed),
        float32_matmul_precision=str(cfg.runner.float32_matmul_precision),
    )


def mean_step_metrics(
    steps: Sequence[Mapping[str, float]], embodiments: Iterable[str]
) -> dict[str, float]:
    """Average step metrics over an update.

    Each ``train/<embodiment>/...`` metric averages over the steps that
    included rows for that robot.
    """
    own = tuple(f"train/{name}/" for name in embodiments)
    totals: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    for metrics in steps:
        for key, value in metrics.items():
            totals[key] += value
            counts[key] += 1
    return {
        key: value / (counts[key] if key.startswith(own) else len(steps))
        for key, value in totals.items()
    }


def _sharding(value: str) -> Sharding:
    if value not in SHARDINGS:
        raise ValueError(
            f"actor.fsdp_config.sharding_strategy {value!r} is not supported by the "
            f"trainer; use one of {SHARDINGS}."
        )
    return value


class TrainActor:
    """One rank of the trainer."""

    def __init__(self, spec: TrainerSpec) -> None:
        self.spec = spec
        self.engine: Fsdp2Engine | None = None
        self._sender: WeightSender | None = None
        self._metric_keys: list[str] | None = None

    def deployment(self) -> dict[str, Any]:
        """Expose process identity separately from model initialization."""
        return {"role": "trainer", "rank": self.rank, "pid": os.getpid()}

    def init(self) -> dict[str, Any]:
        """Join the process group, build the policy and shard it."""
        spec = self.spec
        cuda = torch.cuda.is_available()
        if cuda:
            index = (
                0 if torch.cuda.device_count() == 1 else int(os.environ["LOCAL_RANK"])
            )
            torch.cuda.set_device(index)
            self.device = torch.device("cuda", index)
        else:
            self.device = torch.device("cpu")
        if not dist.is_initialized():
            dist.init_process_group(
                "nccl" if cuda else "gloo",
                timeout=timedelta(minutes=spec.timeout_minutes),
            )
        self.rank, self.world_size = dist.get_rank(), dist.get_world_size()
        torch.set_float32_matmul_precision(spec.float32_matmul_precision)
        seed_process(spec.seed)
        self.backend = get_policy_backend(spec.backend)
        self.objective = spec.loss.build()
        module = self.backend.build(spec.model_cfg).to(self.device)
        if spec.gradient_checkpointing:
            module.gradient_checkpointing_enable()
        self.engine = Fsdp2Engine(
            module,
            units=self.backend.shard_units(module),
            group_of=self.backend.optimizer_group,
            optim=spec.optim,
            device=self.device,
            reshard_after_forward=spec.reshard_after_forward,
            sharding=spec.sharding,
        )
        trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
        return {
            "rank": self.rank,
            "sharding": spec.sharding,
            "units": self.engine.unit_count,
            "trainable_parameters": trainable,
        }

    def train(
        self, plan: RankPlan, parts: list[tuple[list[int], Any]]
    ) -> dict[str, float]:
        """Run one update from this rank's plan.

        Args:
            plan: This rank's share of the update.
            parts: ``(positions, handle)`` pairs: a
                :func:`~rehearsal.ray.pool.hold` handle to some of the rank's rows'
                policy inputs and their positions in ``plan.keys``.
        """
        started = time.perf_counter()
        inputs: list[Any] = [None] * len(plan.keys)
        for (positions, _), values in zip(
            parts, fetch([handle for _, handle in parts]), strict=True
        ):
            for position, value in zip(positions, values, strict=True):
                inputs[position] = value
        fetched = time.perf_counter()
        steps = plan.micro_batches(inputs)
        stacked = time.perf_counter()
        metrics = self.update(steps)
        metrics["perf/train/fetch_time"] = fetched - started
        metrics["perf/train/stack_time"] = stacked - fetched
        return metrics

    def update(self, steps: list[list[MicroBatch]]) -> dict[str, float]:
        """Run one update: every step's micro-batches, one optimizer step each.

        Returns:
            Step metrics averaged over the update's steps (an embodiment's
            over the steps that had its rows), plus the first step's
            ``train/rollout_*`` mismatch.
        """
        engine = self.engine
        onload_started = time.perf_counter()
        engine.onload()
        onload_s = time.perf_counter() - onload_started
        engine.module.train()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        per_step: list[dict[str, float]] = []
        first: dict[str, float] = {}
        for index, micro_batches in enumerate(steps):
            phases: dict[str, float] = defaultdict(float)
            sums: dict[str, torch.Tensor] = {}
            for batch in micro_batches:
                mark = self._mark()
                batch = batch.to(self.device)
                mark = self._lap(phases, "data", mark)
                loss, metric_sums = self.objective.loss(
                    engine.module, self.backend, batch
                )
                mark = self._lap(phases, "forward", mark)
                # FSDP averages gradients over ranks; the weights already
                # normalize over the whole step, so undo the average.
                (loss * self.world_size).backward()
                mark = self._lap(phases, "backward", mark)
                # The trainer owns train/loss, even if the objective reports it too.
                for key, value in {**metric_sums, "train/loss": loss}.items():
                    value = value.detach().to(self.device, torch.float64)
                    sums[key] = sums[key] + value if key in sums else value
            step_metrics = finish_metrics(self._all_reduce(sums))
            mark = self._mark()
            step_metrics.update(engine.step())
            self._lap(phases, "optimizer", mark)
            step_metrics.update({f"perf/train/{k}_time": v for k, v in phases.items()})
            if index == 0:
                first = {
                    _MISMATCH[k]: step_metrics[k]
                    for k in _MISMATCH
                    if k in step_metrics
                }
            per_step.append(step_metrics)
        metrics = mean_step_metrics(per_step, self.spec.embodiments)
        metrics.update(first)
        metrics["train/steps"] = float(len(steps))
        metrics["perf/train/onload_time"] = onload_s
        for role, count in engine.optimizer_steps.items():
            metrics[f"train/{role}/optimizer_steps"] = float(count)
        if self.device.type == "cuda":
            peak = torch.tensor(
                [torch.cuda.max_memory_allocated(self.device) / 2**30],
                device=self.device,
            )
            dist.all_reduce(peak, op=dist.ReduceOp.MAX)
            metrics["perf/train/peak_memory_gib"] = float(peak)
        return metrics

    def _mark(self) -> float:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    def _lap(self, phases: dict[str, float], name: str, since: float) -> float:
        """Add the time since ``since`` (after the device catches up) to ``name``."""
        now = self._mark()
        phases[name] += now - since
        return now

    def _metric_union(self, keys: set[str]) -> list[str]:
        if self.world_size == 1:
            return sorted(keys)
        by_rank = [None] * self.world_size
        dist.all_gather_object(by_rank, keys)
        return sorted(set().union(*by_rank))

    def _all_reduce(self, sums: dict[str, torch.Tensor]) -> dict[str, float]:
        """Fix the metric order on the first step. Missing contributions are zero."""
        if self._metric_keys is None:
            self._metric_keys = self._metric_union(set(sums))
        keys = self._metric_keys
        extra = sums.keys() - keys
        zero = torch.zeros((), device=self.device, dtype=torch.float64)
        values = [sums.get(key, zero) for key in keys]
        # Signal a new key in the same reduction so every rank fails together.
        values.append(torch.ones_like(zero) if extra else zero)
        stacked = torch.stack(values)
        if self.world_size > 1:
            dist.all_reduce(stacked)
        reduced = stacked.tolist()
        if reduced.pop():
            raise ValueError(
                f"Objective introduced metrics after the first step: "
                f"{self._metric_union(extra)}"
            )
        return dict(zip(keys, reduced, strict=True))

    # ----- residency and checkpoints -----

    def sleep(self) -> None:
        """Move parameters and optimizer state to CPU (between phases)."""
        self.engine.offload()

    def wake(self) -> None:
        self.engine.onload()

    def save(self, directory: str) -> None:
        """Sharded state of this rank (DCP); all ranks call it."""
        self.engine.onload()
        self.engine.save(Path(directory))

    def load(self, directory: str) -> None:
        self.engine.onload()
        self.engine.load(Path(directory))

    def save_full_weights(self, path: str) -> None:
        """The full policy state dict, written by rank 0."""
        self.engine.onload()
        self.engine.save_full_weights(Path(path))

    # ----- weight sync (rehearsal/training/weight_sync.py) -----

    def begin_weight_sync(
        self, version: int, transport: str, bucket_size: int, trainable_only: bool
    ) -> int:
        """Start a sync to the rollout workers; returns the bucket count.

        Every rank calls it, then exports each bucket together.
        """
        if transport == "cuda_ipc" and self.device.type != "cuda":
            raise RuntimeError("A CUDA IPC weight sync needs the trainer on GPUs.")
        self.engine.onload()
        self._sender = WeightSender(
            self.engine.module,
            transport=transport,
            bucket_size=int(bucket_size),
            version=int(version),
            device=self.device,
            # CUDA IPC: every rank shares its GPU's copy; tensors: rank 0 sends.
            publish=transport == "cuda_ipc" or self.rank == 0,
            trainable_only=bool(trainable_only),
        )
        return self._sender.total

    def export_weight_bucket(self, index: int) -> WeightBucket | None:
        return self._sender.export(int(index))

    def end_weight_sync(self) -> None:
        """Free the last bucket; safe to call after a failed round."""
        sender, self._sender = self._sender, None
        if sender is not None:
            sender.release()

    def parameter_checksum(self) -> float:
        """Sum of all full parameters, for tests and resume checks."""
        total = 0.0
        for _, tensor in self.engine.iter_full_parameters():
            total += float(tensor.detach().double().sum())
        return total

    def shutdown(self) -> None:
        if dist.is_initialized():
            dist.destroy_process_group()
