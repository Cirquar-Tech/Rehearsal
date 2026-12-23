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

"""The rollout manager: one step of rollouts across every rollout worker.

Each step it plans the groups (:class:`~rehearsal.rollout.planner.ContextPlanner`),
hands each worker a contiguous share of whole groups, gathers the samples
in plan order, lets the group filters judge them and the sampler observe
them, and returns the kept samples with the step's metrics. The samples come
without their policy inputs, which stay on the workers; :meth:`publish`
has each worker hand every trainer rank the rows it trains. It reads the
anchors through its own context source (an index only; frames are read by
the workers) and checks that every worker lists the same anchors.

The manager is a plain object: the driver holds it, and the workers are
reached through a :class:`~rehearsal.ray.pool.WorkerPool` (Ray actors, or objects
in process for tests).

A step runs the phases of ``rollout.phases`` in turn, each a barrier across
all workers: every worker wakes the phase's models, then every worker runs
the phase (the first generates; in a later one the reward model scores what
waited for it). With more than one phase every worker then puts the phase's
models to sleep, so a GPU holds one phase's models at a time. A model wakes
on every worker before any worker runs its phase, as a reward server may span
several workers' GPUs. A failure in any phase raises before the step returns,
so nothing trains on it.

A colocated reward server spans distinct GPUs from the two rollout pools.
A dedicated server has a separate controller and stays resident. Policy
clients receive only the addresses of the servers they use.
"""

from __future__ import annotations

import time
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rehearsal.embodiment_config import EmbodimentConfigs
from rehearsal.ray.pool import LocalWorkers, RayWorkers, WorkerPool, control
from rehearsal.rollout.contexts import (
    ContextSpec,
    GroupOutcome,
    build_context_source,
    resolve_anchor_filters,
    resolve_group_filters,
    resolve_sampler,
)
from rehearsal.rollout.models import ALL_MODELS, REWARD, WORLD_MODEL, RewardEndpoint
from rehearsal.rollout.planner import ContextPlanner
from rehearsal.rollout.sample import Sample
from rehearsal.rollout.storage import commit_step, stage_step, step_path
from rehearsal.rollout.worker import phase_plan
from rehearsal.rollout.world_model_worker import WorldModelWorker
from rehearsal.serving.plan import ServingPlan
from rehearsal.serving.wm_router import PolicyRoute, WMRouterServer


def groups_per_step(cfg: Any) -> int:
    """``rollout.groups_per_step``; by default
    ``algorithm.rollout_epoch * world_model_env.total_num_envs`` branches."""
    given = cfg.rollout.groups_per_step
    if given is not None:
        return int(given)
    branches = int(cfg.algorithm.rollout_epoch) * int(
        cfg.world_model_env.total_num_envs
    )
    group_size = cfg.algorithm.group_size
    if branches % group_size:
        raise ValueError(f"{branches} branches per step do not form whole groups.")
    return branches // group_size


def phase_name(index: int, models: frozenset[str]) -> str:
    """A phase's name in metrics and logs: ``generation`` for the first, its
    models for a later one (``reward``)."""
    return "generation" if index == 0 else "+".join(sorted(models))


def split_evenly(items: Sequence[Any], parts: int) -> list[list[Any]]:
    """``items`` in ``parts`` contiguous slices whose sizes differ by at most one."""
    count = len(items)
    return [
        list(items[part * count // parts : (part + 1) * count // parts])
        for part in range(parts)
    ]


@dataclass
class StepRollout:
    """One step's rollout.

    Attributes:
        samples: The kept groups' samples, in plan order.
        outcomes: Every group's outcome, dropped ones included.
        metrics: Rollout, worker and context metrics.
        holders: Original worker index by sample uid. Live rollouts use it to
            fetch inputs. Replay uses it as a hint for rank assignment.
    """

    samples: list[Sample]
    outcomes: list[GroupOutcome]
    metrics: dict[str, float]
    holders: dict[str, int] = field(default_factory=dict)


class RolloutManager:
    """Runs each step's rollout on the workers.

    Args:
        cfg: The run config.
        workers: The rollout workers, already built (``init`` not yet called).
        world_models: The separate world-model pool. In-process tests may
            omit it for a local replica per worker.
        routes: World-model engines eligible for each policy worker.
        reward_controllers: Managed servers on exclusively reserved devices.
        rollout_gpus: Distinct physical GPUs reserved for rollout, if known.
        log: Receives a line as each phase of a step ends (the training CLI
            logs it at DEBUG); ``None`` logs nothing.
    """

    def __init__(
        self,
        cfg: Any,
        workers: WorkerPool,
        log: Callable[[str], None] | None = None,
        *,
        world_models: WorkerPool | None = None,
        routes: Sequence[Sequence[int]] | None = None,
        reward_controllers: WorkerPool | None = None,
        rollout_gpus: int | None = None,
    ) -> None:
        self.cfg = cfg
        self.workers = workers
        if world_models is None:
            if not isinstance(workers, LocalWorkers):
                raise ValueError("A distributed rollout needs a world-model pool.")
            world_models = LocalWorkers(
                [
                    WorldModelWorker(w.cfg, models=w.models_path, rank=w.rank)
                    for w in workers.workers
                ]
            )
        self.world_models = world_models
        self.reward_controllers = reward_controllers
        self.rollout_gpus = rollout_gpus
        policies, replicas = len(workers), len(world_models)
        if policies and not replicas:
            raise ValueError("A rollout needs at least one world-model worker.")
        if routes is None:
            routes = [list(range(replicas)) for _ in range(policies)]
        if len(routes) != policies or any(
            not row or any(not 0 <= rank < replicas for rank in row) for row in routes
        ):
            raise ValueError("Each policy needs a valid route to a world-model worker.")
        self.routes = [list(route) for route in routes]
        self.log = log
        spec = ContextSpec.from_config(cfg.rollout)
        self.robots = EmbodimentConfigs(cfg)
        source = build_context_source(spec, self.robots)
        try:
            anchors = source.anchors()
            identity = source.identity()
        finally:
            source.close()
        self.planner = ContextPlanner(
            anchors,
            source_identity={
                "source": spec.source,
                "data": identity,
                "sampler": spec.sampler,
                "sampler_args": spec.sampler_args,
            },
            sampler=resolve_sampler(spec),
            filters=resolve_anchor_filters(spec),
            group_filters=resolve_group_filters(spec),
            group_size=cfg.algorithm.group_size,
            seed=int(cfg.world_model.seed),
        )
        self.source_identity = identity
        self.groups_per_step = groups_per_step(cfg)
        save_dir = cfg.rollout.save.dir
        self.save_dir = None if save_dir is None else Path(str(save_dir))
        self.phases = phase_plan(cfg.rollout.phases)
        self._transport = cfg.rollout.services.world_model
        self.router: WMRouterServer | None = None
        self.serving_plan: ServingPlan | None = None
        self._holders: dict[str, int] = {}
        self._startup = float(cfg.rollout.startup_timeout_s)
        self._transition = float(cfg.rollout.transition_timeout_s)
        if not (
            0 < self._startup < float("inf") and 0 < self._transition < float("inf")
        ):
            raise ValueError(
                "Rollout startup_timeout_s and transition_timeout_s must be finite and positive."
            )

    def _start_servers(self, deadline: float) -> list[RewardEndpoint]:
        """Resolve model requirements before assigning GPUs or starting anything."""
        from rehearsal.rewards import reward_spec

        policies = len(self.workers)
        first = self.robots.first
        if reward_spec(first).srt is None:
            return [RewardEndpoint(())] * policies
        from rehearsal.rewards.sglang.http import server_urls

        external = server_urls(first.reward_model)
        if external:
            # The external service's GPU allocation is unknown.
            self.rollout_gpus = None
            return [RewardEndpoint(tuple(external))] * policies

        if self.cfg.rollout.placement.reward_mode == "dedicated":
            controllers = self.reward_controllers
            if not controllers:
                raise ValueError("Missing controllers for dedicated reward servers.")
            locations = control(
                [
                    (self.workers, "placement", [()] * policies),
                    (controllers, "init", [()] * len(controllers)),
                ],
                timeout=deadline - time.monotonic(),
            )
            servers = locations[policies:]
            all_urls = tuple(url for _, url in servers)
            routes = [
                [url for node, url in servers if place and node == place["node"]]
                or list(all_urls)
                for place in locations[:policies]
            ]
            # A dedicated-only node has no local policy clients. Keep its
            # servers reachable even if each policy has a local route too.
            assigned = {url for row in routes for url in row}
            for url in all_urls:
                if url not in assigned:
                    min(routes, key=len).append(url)
            return [RewardEndpoint(tuple(route)) for route in routes]
        pools = (self.workers, self.world_models)
        placements = control(
            [(pool, "placement", [()] * len(pool)) for pool in pools],
            timeout=deadline - time.monotonic(),
        )
        if any(p is None for p in placements[:policies]):
            raise ValueError(
                "Managed SRT requires a GPU placement for every policy worker."
            )
        # Group physical devices first, then fold the launches back into one
        # call per actor. A multi-GPU WM engine may own several SRT servers.
        devices = []
        spans = []
        for placement in placements:
            start = len(devices)
            if placement is not None:
                devices.extend(
                    {"node": placement["node"], "gpus": gpu}
                    for gpu in placement["gpus"].split(",")
                )
            spans.append(slice(start, len(devices)))
        plan = ServingPlan.for_srt(
            devices, policies, int(first.reward_model.server.gpus_per_server)
        )
        starts = [(tuple(gpus for (gpus,) in plan.starts[span]),) for span in spans]
        results = control(
            [
                (self.workers, "start_reward_servers", starts[:policies]),
                (self.world_models, "start_reward_servers", starts[policies:]),
            ],
            timeout=deadline - time.monotonic(),
        )
        urls = [url for worker in results for url in worker]
        self.serving_plan = plan
        return [
            RewardEndpoint(tuple(urls[host] for host in route)) for route in plan.routes
        ]

    def init_workers(self) -> list[dict[str, Any]]:
        """Publish a usable deployment or unwind all successfully started hosts."""
        try:
            return self._init_workers()
        except BaseException as error:
            try:
                self.shutdown()
            except Exception as cleanup:
                error.add_note(f"Rollout cleanup also failed: {cleanup!r}")
            raise

    def _init_workers(self) -> list[dict[str, Any]]:
        deadline = time.monotonic() + self._startup
        endpoints = self._start_servers(deadline)
        pool = self.world_models
        self.router = WMRouterServer(
            max_bytes=self._transport.max_bytes,
            policy=self._transport.routing,
            timeout=self._transition,
        )
        router = self.router.endpoint
        handles = control(
            [(pool, "init", [(router, i) for i in range(len(pool))])],
            timeout=deadline - time.monotonic(),
        )
        self.world_endpoints = handles
        policy_nodes = (
            [bundle.node_id for bundle in self.workers.group.bundles]
            if isinstance(self.workers, RayWorkers)
            else [router.node] * len(self.workers)
        )
        self.router.configure(handles, self.routes, policy_nodes)
        consumers = Counter(i for route in self.routes for i in route)
        args = [
            (
                endpoint,
                [handles[i] for i in route],
                tuple(consumers[i] for i in route),
                PolicyRoute(router, policy_id, tuple(route)),
            )
            for policy_id, (endpoint, route) in enumerate(
                zip(endpoints, self.routes, strict=True)
            )
        ]
        infos = control(
            [(self.workers, "init", args)], timeout=deadline - time.monotonic()
        )
        for info in infos:
            if (
                info.pop("source_identity") != self.source_identity
                or info["anchors"] != self.planner.source_anchor_count
            ):
                raise RuntimeError(
                    f"Rollout worker {info['rank']} reads other data than the manager."
                )
        return infos

    def generate(self, step: int) -> StepRollout:
        """Plan, roll out and review step ``step``.

        Raises:
            ContextsExhausted: The sampler has no anchor left.
        """
        target = step_path(self.save_dir, step) if self.save_dir is not None else None
        if target is not None and target.exists():
            raise FileExistsError(
                f"Rollout {target} exists. Choose another rollout.save.dir."
            )
        started = time.perf_counter()
        plans = self.planner.plan(step, self.groups_per_step)
        shares = split_evenly(plans, len(self.workers))
        staging = stage_step(target) if target is not None else None
        calls = [(int(step), share, staging) for share in shares]
        results, phases = self._run_phases(calls)
        groups = [group for result in results for group in result["groups"]]
        self._holders = {
            sample.uid: worker
            for worker, result in enumerate(results)
            for group in result["groups"]
            for sample in group
        }
        review = self.planner.review(step, plans, groups)
        metrics = {**_combine([r["metrics"] for r in results]), **review.metrics}
        metrics.update(phases)
        metrics.update(_score_metrics(review.outcomes))
        metrics.update(_embodiment_metrics(review.outcomes))
        if staging is not None:
            commit_step(staging, target, step, shares, review.outcomes)
        # Workers count settled trajectories, including groups dropped by review.
        elapsed = time.perf_counter() - started
        metrics["perf/rollout_time"] = elapsed
        branches_per_sec = metrics["rollout/branches"] / elapsed
        metrics["perf/rollout/branches_per_sec"] = branches_per_sec
        metrics["perf/rollout/chunks_per_sec"] = metrics["rollout/chunks"] / elapsed
        if self.rollout_gpus is not None:
            metrics["perf/rollout/branches_per_gpu_sec"] = (
                branches_per_sec / self.rollout_gpus
            )
        return StepRollout(
            samples=review.kept,
            outcomes=review.outcomes,
            metrics=metrics,
            holders=self._holders,
        )

    def publish(
        self, keys: Sequence[Sequence[tuple[str, int]]]
    ) -> list[list[tuple[list[int], Any]]]:
        """Each trainer rank's policy inputs of the last step, from the
        workers that hold them; every worker then drops what it held.

        Args:
            keys: For each rank, the ``(uid, chunk)`` rows it trains, in order.

        Returns:
            For each rank, ``(positions, handle)`` parts: one worker's handle
            to the rank's rows it holds, and their positions in the rank's
            order.
        """
        requests: list[dict[int, list]] = [
            defaultdict(list) for _ in range(len(self.workers))
        ]
        positions: list[dict[int, list[int]]] = [defaultdict(list) for _ in keys]
        for rank, rank_keys in enumerate(keys):
            for position, key in enumerate(rank_keys):
                worker = self._holders[key[0]]
                requests[worker][rank].append(key)
                positions[rank][worker].append(position)
        held = self.workers.each("publish", [(dict(r),) for r in requests])
        return [
            [(positions[rank][w], held[w][rank]) for w in sorted(positions[rank])]
            for rank in range(len(keys))
        ]

    def _run_phases(
        self, calls: list[tuple[int, list, Path | None]]
    ) -> tuple[list[dict[str, Any]], dict[str, float]]:
        """Every phase of the plan; each worker's last groups with its metrics
        of every phase, and the seconds of each phase's wake, run and sleep
        (``perf/rollout/<phase>/<action>_time``)."""
        workers = len(self.workers)
        timings: dict[str, float] = {}
        metrics: list[dict[str, float]] = [{} for _ in range(workers)]

        @contextmanager
        def timed(name: str, action: str):
            started = time.perf_counter()
            yield
            seconds = time.perf_counter() - started
            timings[f"perf/rollout/{name}/{action}_time"] = seconds
            if self.log is not None:
                self.log(f"rollout phase {name} {action}: {seconds:.1f}s")

        for index, models in enumerate(self.phases):
            name = phase_name(index, models)
            with timed(name, "wake"):
                self._switch("wake", models)
            with timed(name, "run"):
                if index == 0:
                    self.router.open()
                    try:
                        outputs = self.workers.each("generate", calls)
                        self.router.drain()
                    except BaseException:
                        self.router.abort()
                        raise
                else:
                    outputs = self.workers.each("run_phase", [(index,)] * workers)
            if WORLD_MODEL in models:
                timings.update(self.router.take_metrics())
                timings.update(
                    _combine(
                        self.world_models.each(
                            "take_metrics", [()] * len(self.world_models)
                        )
                    )
                )
            for worker, output in enumerate(outputs):
                metrics[worker].update(output["metrics"])
            if len(self.phases) > 1:
                with timed(name, "sleep"):
                    self._switch("sleep", models)
        results = [
            {"groups": output["groups"], "metrics": worker_metrics}
            for output, worker_metrics in zip(outputs, metrics, strict=True)
        ]
        return results, timings

    def _switch(self, method: str, models: frozenset[str]) -> None:
        """Acknowledge all physical transitions before the next phase runs."""
        deadline = time.monotonic() + self._transition
        clients = [
            (self.workers, method, [(tuple(sorted(models)),)] * len(self.workers))
        ]
        if WORLD_MODEL in models:
            clients.append((self.world_models, method, [()] * len(self.world_models)))
        # A custom scorer's reload/offload hooks may contact a remote host.
        # Keep the server available throughout those calls, even across nodes.
        barriers = [clients]
        if self.serving_plan is not None and REWARD in models:
            barriers.append(
                [
                    (pool, f"{method}_reward_server", [()] * len(pool))
                    for pool in (self.workers, self.world_models)
                ]
            )
        if method == "wake":
            if self.reward_controllers is not None and REWARD in models:
                controllers = self.reward_controllers
                barriers.append(
                    [(controllers, "check_health", [()] * len(controllers))]
                )
            clients.reverse()
            barriers.reverse()
        for calls in barriers:
            control(calls, timeout=deadline - time.monotonic())

    def sleep(self) -> None:
        """Free the rollout GPUs for training (shared GPUs)."""
        self._switch("sleep", ALL_MODELS)

    def deployment(self) -> dict[str, Any]:
        """Collect host identities and endpoint metadata without access tokens."""
        pools = (self.workers, self.world_models, self.reward_controllers)
        return {
            "workers": control(
                [
                    (pool, "deployment", [()] * len(pool))
                    for pool in pools
                    if pool is not None
                ],
                timeout=self._transition,
            ),
            "routes": self.routes,
            "world_endpoints": [
                {
                    "url": endpoint.url,
                    "node": endpoint.node,
                    "replicas": endpoint.replicas,
                    "micro_batch": endpoint.micro_batch,
                    "protocols": endpoint.protocols,
                    "capacity": endpoint.capacity,
                }
                for endpoint in self.world_endpoints
            ],
        }

    def shutdown(self) -> None:
        # Stop clients before their hosts. Always unwind other pools on error.
        with ExitStack() as close:
            if self.router is not None:
                # Keep the control service up through the last WM completion.
                close.callback(self.router.close)
                self.router = None
            for pool in (self.reward_controllers, self.world_models, self.workers):
                if pool is not None:
                    close.callback(
                        control,
                        [(pool, "shutdown", [()] * len(pool))],
                        timeout=self._transition,
                    )

    def state_dict(self) -> dict[str, Any]:
        return self.planner.state_dict()

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.planner.load_state_dict(state)


#: Worker totals add up. Wall times and maxima take the slowest worker.
_SUMMED = (
    "branches",
    "chunks",
    "batches",
    "items",
    "requests",
    "_count",
    "_bytes",
    "errors",
    "timeouts",
    "cancelled",
)
_SLOWEST = ("_time", "_max")


def _combine(per_worker: Sequence[dict[str, float]]) -> dict[str, float]:
    values: dict[str, list[float]] = defaultdict(list)
    reward_rows: dict[str, float] = defaultdict(float)
    for metrics in per_worker:
        for key, value in metrics.items():
            # Reward means cover scored chunks, including those later cut
            # from a branch during deferred scoring.
            if key.startswith("rollout/reward/") and not key.endswith("_count"):
                rows = metrics["perf/rollout/reward/items"]
                value *= rows
                reward_rows[key] += rows
            values[key].append(float(value))
    combined = {}
    for key, items in values.items():
        if key in reward_rows:
            combined[key] = sum(items) / reward_rows[key]
        elif key.endswith(_SUMMED):
            combined[key] = sum(items)
        elif key.endswith(_SLOWEST):
            combined[key] = max(items)
        else:
            combined[key] = sum(items) / len(items)
    return combined


def _score_metrics(outcomes: Sequence[GroupOutcome]) -> dict[str, float]:
    """Episode ends of every branch, dropped groups included, and the scores
    of the branches whose reward-model verdicts were valid."""
    branches = sum(len(outcome.scores) for outcome in outcomes)
    if not branches:
        return {}
    valid = [
        [s for s, ok in zip(outcome.scores, outcome.reward_valid, strict=True) if ok]
        for outcome in outcomes
    ]
    scores = [score for group in valid for score in group]
    ends = Counter(end.value for outcome in outcomes for end in outcome.ends)
    metrics = {
        **{f"rollout/end_{end}": n / branches for end, n in sorted(ends.items())},
        "rollout/invalid_reward_fraction": (branches - len(scores)) / branches,
    }
    if scores:
        metrics.update(
            {
                "rollout/score_mean": sum(scores) / len(scores),
                "rollout/score_max": max(scores),
                "rollout/score_min": min(scores),
            }
        )
    if outcomes[0].plan.size > 1:
        same = sum(len(set(group)) == 1 for group in valid if group)
        metrics["rollout/same_score_groups"] = same / len(outcomes)
    return metrics


def _embodiment_metrics(outcomes: Sequence[GroupOutcome]) -> dict[str, float]:
    """Each robot's groups and score metrics under ``rollout/<embodiment>/``."""
    by_embodiment: dict[str, list[GroupOutcome]] = defaultdict(list)
    for outcome in outcomes:
        by_embodiment[outcome.plan.anchor.embodiment].append(outcome)
    metrics = {}
    for name, own in sorted(by_embodiment.items()):
        metrics[f"rollout/{name}/groups"] = float(len(own))
        for key, value in _score_metrics(own).items():
            metrics[key.replace("rollout/", f"rollout/{name}/", 1)] = value
    return metrics
