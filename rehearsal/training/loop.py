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

"""The synchronous on-policy training loop.

One step is one policy update, and every phase is a line of :func:`train`:

    rollout   the rollout side produces the step's samples
    plan      advantages over the whole update, then each rank's share
    publish   each rank gets handles to its rows' policy inputs
    train     every trainer rank fetches its rows and runs the update
    sync      the new weights reach the rollout policies
    evaluate  a simulator evaluation of the new policy when due
    save      commit a checkpoint when due
    report    the step's metrics go to the metric sink

The loop holds no models. It drives the trainer ranks and the rollout workers
through worker pools (Ray actors in a run, objects in process in tests) and
gets samples from a rollout source: the :class:`RolloutManager`, or
:class:`SavedRollouts` to train from rollouts saved earlier (``train_only``).
It plans from the samples' scalars; their policy inputs go from where the
source holds them straight to the trainer ranks.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import torch
from omegaconf import OmegaConf

from rehearsal.policies import policy_backend
from rehearsal.ray.pool import WorkerPool
from rehearsal.rollout.contexts import ContextsExhausted
from rehearsal.rollout.manager import StepRollout
from rehearsal.rollout.sample import Sample
from rehearsal.rollout.storage import load_replay_step, step_path
from rehearsal.training.advantages import compute_advantages
from rehearsal.training.batch import TrainRows, collate, rank_plans, sample_inputs
from rehearsal.training.checkpoint import load_checkpoint, save_checkpoint
from rehearsal.training.functions import resolve_function
from rehearsal.training.metrics import MetricSink
from rehearsal.training.weight_sync import SyncOptions, sync_options, sync_weights
from rehearsal.utils.logging import get_logger


class RolloutSource(Protocol):
    """Where a step's samples come from."""

    def generate(self, step: int) -> StepRollout: ...

    def publish(
        self, keys: Sequence[Sequence[tuple[str, int]]]
    ) -> list[list[tuple[list[int], Any]]]:
        """For each trainer rank, ``(positions, handle)`` parts holding the
        policy inputs of its ``(uid, chunk)`` rows of the last step."""
        ...

    def sleep(self) -> None: ...

    def state_dict(self) -> dict[str, Any]: ...

    def load_state_dict(self, state: Mapping[str, Any]) -> None: ...


class Evaluator(Protocol):
    """Evaluates the rollout policies (:class:`~rehearsal.rollout.evaluation.SceneEvaluator`)."""

    @property
    def identity(self) -> Mapping[str, Any]: ...

    def run(self, step: int) -> dict[str, float]: ...


class SavedRollouts:
    """Rollouts saved by an earlier run (``rollout.save.dir``), step by step.

    Each sample keeps its original worker and dropped groups stay dropped.
    Training ends cleanly only after a contiguous run of committed steps.
    """

    def __init__(
        self,
        directory: str | Path,
        *,
        embodiments: Sequence[str],
        validate_input: Callable[[Mapping[str, Any], int], None] | None = None,
    ) -> None:
        self.directory = Path(directory)
        self._indices = {name: i for i, name in enumerate(embodiments)}
        self._validate_input = validate_input
        self._samples: list[Sample] = []
        self._next_step: int | None = None

    def generate(self, step: int) -> StepRollout:
        started = time.perf_counter()
        data = load_replay_step(self.directory, step)
        if data is None:
            if step != self._next_step:
                raise FileNotFoundError(
                    f"No saved rollout at {step_path(self.directory, step)}."
                )
            raise ContextsExhausted(f"No saved rollout for step {step}.")
        samples, holders = data
        # Only retained branches matter. A step need not cover all robots.
        for sample in samples:
            name = sample.embodiment
            if name not in self._indices:
                raise ValueError(
                    f"Replay sample {sample.uid!r} has embodiment {name!r}, "
                    f"expected one of {list(self._indices)}."
                )
            if self._validate_input is not None:
                index = self._indices[name]
                for chunk in sample.steps:
                    if chunk.policy_inputs is None:
                        raise ValueError(f"Missing replay inputs for {sample.uid!r}.")
                    self._validate_input(chunk.policy_inputs, index)
        self._next_step = step + 1
        self._samples = samples
        metrics = {"perf/replay_time": time.perf_counter() - started}
        return StepRollout(
            samples=samples, outcomes=[], metrics=metrics, holders=holders
        )

    def publish(
        self, keys: Sequence[Sequence[tuple[str, int]]]
    ) -> list[list[tuple[list[int], Any]]]:
        """The inputs themselves: the saved samples carry them."""
        return [
            [(list(range(len(rank_keys))), sample_inputs(self._samples, rank_keys))]
            for rank_keys in keys
        ]

    def sleep(self) -> None:
        pass

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        del state


@dataclass(frozen=True)
class LoopOptions:
    """The loop keys of a recipe.

    Attributes:
        max_steps: Updates to run in total (``runner.max_epochs``, capped by
            a non-negative ``runner.max_steps``).
        save_interval: Commit a checkpoint every this many updates, and after
            the last; ``0`` never saves.
        algorithm: Resolved algorithm settings shared by both training functions.
        branches_per_step: Branches per optimizer step
            (``actor.branches_per_step``); ``None`` sizes steps by rows.
        rows_per_step: Without ``branches_per_step``, an epoch is split into
            ``round(rows / rows_per_step)`` steps, bounded between one and
            the retained branch count (``actor.global_batch_size``).
        micro_batch_rows: Rows per micro-batch on a rank
            (``actor.micro_batch_size``).
        critic: Whether the policy supplies values and needs return targets.
        seed: Seed of the step partitions (``actor.seed``).
        checkpoint_root: Where checkpoints are committed.
        resume_dir: A committed checkpoint to continue from.
        colocated: Request shared GPUs when the run has live rollout workers.
        sync: Weight sync transport and bucket size, absent during replay.
        eval_at_start: Evaluate before the first update of a run that has
            not evaluated yet (``runner.eval_at_start``).
        eval_interval: Evaluate after every this many updates
            (``runner.imagined_eval_interval``); ``0`` never.
        embodiments: The run's embodiments in sorted order.
    """

    max_steps: int
    save_interval: int
    algorithm: dict[str, Any]
    branches_per_step: int | None
    rows_per_step: int
    micro_batch_rows: int
    critic: bool
    seed: int
    checkpoint_root: Path
    resume_dir: Path | None
    colocated: bool
    sync: SyncOptions | None
    embodiments: tuple[str, ...]
    eval_at_start: bool = False
    eval_interval: int = 0

    @property
    def evaluates(self) -> bool:
        return self.eval_at_start or self.eval_interval > 0


#: The update's console line: (label, metric, format), shown when reported.
SUMMARY = (
    ("rollout", "perf/rollout_time", "{:.1f}s"),
    ("replay", "perf/replay_time", "{:.1f}s"),
    ("train", "perf/train_time", "{:.1f}s"),
    ("step", "perf/step_time", "{:.1f}s"),
    ("branches", "train/branches", "{:.0f}"),
    ("rows", "train/rows", "{:.0f}"),
    ("score", "rollout/score_mean", "{:.3f}"),
    ("invalid", "rollout/invalid_reward_fraction", "{:.1%}"),
    ("loss", "train/loss", "{:.4g}"),
    ("kl", "train/approx_kl", "{:.2e}"),
    ("actor_grad_norm", "train/actor/grad_norm", "{:.3g}"),
    ("critic_grad_norm", "train/critic/grad_norm", "{:.3g}"),
)


def rank_metrics(per_rank: Sequence[dict[str, float]]) -> dict[str, float]:
    """One update's trainer metrics from every rank's: the slowest rank's
    times (``*_time``), rank 0's of the rest (the ranks reduce those
    together, so they agree)."""
    metrics = dict(per_rank[0])
    for key in metrics:
        if key.endswith("_time"):
            metrics[key] = max(rank[key] for rank in per_rank)
    return metrics


def embodiment_counts(rows: TrainRows) -> dict[str, float]:
    """Count branches and rows per embodiment for this update."""
    branches = torch.zeros(rows.branches, dtype=torch.long)
    branches[rows.sample] = rows.embodiment
    return {
        f"train/{name}/{key}": float((own == position).sum())
        for position, name in enumerate(rows.embodiments)
        for key, own in (("branches", branches), ("rows", rows.embodiment))
    }


def summary_line(report: dict[str, float]) -> str:
    """The :data:`SUMMARY` fields of one update's metrics, in one line."""
    return ", ".join(
        f"{label} {fmt.format(report[key])}"
        for label, key, fmt in SUMMARY
        if key in report
    )


def loop_options(cfg: Any) -> LoopOptions:
    """Read the loop options of a recipe."""
    from rehearsal.embodiment_config import EmbodimentConfigs

    robots = EmbodimentConfigs(cfg)
    algorithm = OmegaConf.to_container(cfg.algorithm, resolve=True)
    resolve_function(algorithm["advantage_fn"], kind="algorithm.advantage_fn")

    runner = cfg.runner
    sync = None if cfg.rollout.load_dir else sync_options(cfg)
    colocated = cfg.rollout.colocated
    if colocated is None:
        # CUDA IPC syncs between processes on one GPU, so it implies sharing.
        colocated = sync is not None and sync.transport == "cuda_ipc"
    return LoopOptions(
        max_steps=runner.max_epochs
        if runner.max_steps < 0
        else min(runner.max_epochs, runner.max_steps),
        save_interval=runner.save_interval,
        algorithm=algorithm,
        branches_per_step=cfg.actor.branches_per_step,
        rows_per_step=cfg.actor.global_batch_size,
        micro_batch_rows=cfg.actor.micro_batch_size,
        critic=policy_backend(robots.first).spec(robots.first).has_value_head,
        seed=cfg.actor.seed,
        checkpoint_root=Path(str(runner.logger.log_path))
        / str(runner.logger.experiment_name)
        / "checkpoints",
        resume_dir=None if runner.resume_dir is None else Path(str(runner.resume_dir)),
        colocated=colocated,
        sync=sync,
        eval_at_start=runner.eval_at_start,
        eval_interval=runner.imagined_eval_interval,
        embodiments=robots.names,
    )


def train(
    options: LoopOptions,
    trainers: WorkerPool,
    rollout: RolloutSource,
    rollout_workers: WorkerPool | None = None,
    *,
    log: Callable[[str], None] = get_logger().info,
    metrics: MetricSink | None = None,
    evaluator: Evaluator | None = None,
    policy_home: Sequence[int] | None = None,
    trainer_nodes: Sequence[tuple[str, str]] | None = None,
) -> list[dict[str, float]]:
    """Run the loop to ``options.max_steps`` updates; returns each step's metrics.

    Args:
        options: The loop options.
        trainers: The trainer ranks, built and ``init``-ed.
        rollout: The source of each step's samples.
        rollout_workers: The rollout workers that receive the weights;
            ``None`` when nothing rolls out (``train_only``).
        log: Receives a line per event.
        metrics: Receives each step's metrics, keyed by the number of
            updates completed; the caller closes it.
        evaluator: Evaluates the rollout policies when ``options`` asks.
        policy_home: The trainer on each policy worker's device.
        trainer_nodes: Trainer nodes for balancing within a shared deployment.
    """
    ranks = len(trainers)
    # Replay keeps the recipe's weight transport but has no GPUs to hand over.
    shared = options.colocated and rollout_workers is not None
    start = 0
    last_eval = -1
    if options.resume_dir is not None:
        state = load_checkpoint(options.resume_dir, trainers)
        rollout.load_state_dict(state["rollout"])
        start = int(state["global_step"])
        evaluated = state.get("evaluation") or {}
        if (
            evaluator is not None
            and evaluated
            and evaluated.get("identity") != evaluator.identity
        ):
            raise ValueError(
                f"{options.resume_dir} was evaluated with another protocol."
            )
        last_eval = int(evaluated.get("last_step", -1))
        log(f"Resumed {options.resume_dir} at update {start}.")

    def sync(version: int, *, trainable_only: bool) -> dict[str, float]:
        if rollout_workers is None:
            return {}
        return sync_weights(
            trainers,
            rollout_workers,
            version=version,
            transport=options.sync.transport,
            bucket_size=options.sync.bucket_size,
            trainable_only=trainable_only,
        )

    def save(step: int) -> None:
        path = save_checkpoint(
            options.checkpoint_root,
            step,
            trainers,
            rollout_state=rollout.state_dict(),
            evaluation_state=None
            if evaluator is None
            else {"identity": dict(evaluator.identity), "last_step": last_eval},
        )
        log(f"Committed {path}.")

    def evaluate(step: int) -> dict[str, float]:
        nonlocal last_eval
        if shared:
            # The simulators and the rollout policy get the GPUs alone.
            trainers.each("sleep", [()] * ranks)
            rollout.sleep()
        result = evaluator.run(step)
        last_eval = step
        log(
            f"evaluation at update {step}: success rate "
            f"{result.get('eval/success_rate', float('nan')):.4f} over "
            f"{int(result.get('eval/episodes', 0))} episodes, "
            f"{result.get('perf/eval_time', 0.0):.0f}s"
        )
        return result

    # The rollout policies start from the trainer's weights, all of them.
    sync(start, trainable_only=False)
    history: list[dict[str, float]] = []
    if evaluator is not None and options.eval_at_start and last_eval < 0:
        # Logged at the update count it evaluated; not an update of history.
        initial = evaluate(start)
        if metrics is not None:
            metrics.log(initial, start)
    saved = start
    done = start
    for step in range(start, options.max_steps):
        started = time.perf_counter()
        if shared:
            trainers.each("sleep", [()] * ranks)
        trainers_slept = time.perf_counter()
        try:
            result = rollout.generate(step)
        except ContextsExhausted as reason:
            log(f"No rollouts left at update {step} ({reason}); ending the run.")
            break
        generated = time.perf_counter()
        if shared:
            rollout.sleep()
        rolled = time.perf_counter()
        if not result.samples:
            raise RuntimeError(f"Update {step} kept no group to train on.")

        estimated = compute_advantages(
            result.samples, options.algorithm, critic=options.critic
        )
        rows = collate(estimated, options.embodiments)
        # Outside a shared deployment, worker IDs still give replay and live
        # training the same initial partition. Only shared GPUs have real homes.
        homes = {
            uid: policy_home[worker] if policy_home is not None else worker % ranks
            for uid, worker in result.holders.items()
        }
        home = torch.tensor([homes[uid] for uid in rows.uids]) if homes else None
        plans = rank_plans(
            rows,
            branches_per_step=options.branches_per_step,
            rows_per_step=options.rows_per_step,
            update_epochs=options.algorithm["update_epoch"],
            world_size=ranks,
            micro_batch_rows=options.micro_batch_rows,
            reduction=options.algorithm["reduction"],
            seed=options.seed + 1_000_003 * 97 * step,
            home=home,
            trainer_nodes=trainer_nodes,
        )
        placement_metrics = {}
        if shared:
            placement_metrics["perf/trainer_sleep_time"] = trainers_slept - started
            placement_metrics["perf/rollout_sleep_time"] = rolled - generated
            if homes:
                off_home = sum(
                    homes[uid] != rank
                    for rank, plan in enumerate(plans)
                    for uid, _ in plan.keys
                )
                placement_metrics["perf/train/rows_off_home"] = float(off_home)
        planned = time.perf_counter()
        parts = rollout.publish([plan.keys for plan in plans])
        published = time.perf_counter()
        train_metrics = rank_metrics(
            trainers.each(
                "train", [(plan, part) for plan, part in zip(plans, parts, strict=True)]
            )
        )
        # The object stores free the inputs once no reference to them is left.
        del parts
        trained = time.perf_counter()
        done = step + 1

        sync_metrics = sync(done, trainable_only=True)
        synced = time.perf_counter()
        eval_metrics = (
            evaluate(done)
            if evaluator is not None
            and options.eval_interval > 0
            and done % options.eval_interval == 0
            else {}
        )
        evaluated_at = time.perf_counter()
        if options.save_interval > 0 and (
            done % options.save_interval == 0 or done == options.max_steps
        ):
            save(done)
            saved = done
        checkpointed = time.perf_counter()
        report = {
            **result.metrics,
            # The filters' and the estimator's statistics.
            **estimated.metrics,
            **train_metrics,
            **sync_metrics,
            **eval_metrics,
            "train/branches": float(rows.branches),
            "train/rows": float(len(rows)),
            **embodiment_counts(rows),
            **placement_metrics,
            "perf/plan_time": planned - rolled,
            "perf/publish_time": published - planned,
            "perf/train_time": trained - published,
            "perf/sync_time": synced - trained,
            "perf/save_time": checkpointed - evaluated_at,
            "perf/step_time": time.perf_counter() - started,
        }
        history.append({"step": float(step), **report})
        if metrics is not None:
            metrics.log(report, done)
        log(f"update {done}/{options.max_steps}: {summary_line(report)}")
    if options.save_interval > 0 and saved != done:
        # The run ended early: keep what it trained.
        save(done)
    return history
