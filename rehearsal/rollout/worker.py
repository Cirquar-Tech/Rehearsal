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

"""One policy actor: branch state, policy inference, scoring and storage.

A :class:`RolloutWorker` is a plain class; the rollout manager runs one per
rollout GPU as a Ray actor (``ray.remote(RolloutWorker)`` in an
:class:`~rehearsal.ray.actor_group.ActorGroup`), and tests run it in process.
Each worker builds its own context source, so frames are read where they are
used and only group plans (a few hundred bytes each) reach it. It runs the
rollout function for the groups it is handed on one event loop of its own;
the policy, world-model and reward services batch whatever branches wait at
the same time. It saves its samples (and optionally a video) when the recipe
asks, and returns them without their policy inputs: it keeps those until
:meth:`RolloutWorker.publish` hands each trainer rank the rows it trains, so
the inputs never pass through the driver.

A step runs the phases of ``rollout.phases`` in turn; the manager wakes and
puts to sleep each phase's models on every worker. :meth:`RolloutWorker.generate`
runs the first phase. While the reward model sleeps there, its requests wait
and the worker keeps the samples; :meth:`RolloutWorker.run_phase` runs each
later phase (the reward model's scores every waiting request) and, after the
last, settles the samples and returns them.
"""

from __future__ import annotations

import asyncio
import functools
import os
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from rehearsal.core.observation import EMBODIMENTS
from rehearsal.embodiment_config import EmbodimentConfigs
from rehearsal.ray.pool import hold
from rehearsal.registry import resolve
from rehearsal.rollout.contexts import ContextSpec, GroupPlan, build_context_source
from rehearsal.rollout.imagined import (
    EmbodimentOptions,
    EmbodimentRollout,
    RolloutEnv,
    settle_sample,
)
from rehearsal.rollout.models import (
    ALL_MODELS,
    REWARD,
    RewardEndpoint,
    RewardHost,
    build_rollout_models,
)
from rehearsal.rollout.sample import Sample
from rehearsal.rollout.storage import rank_directory, save_samples
from rehearsal.rollout.videos import VideoRecorder
from rehearsal.services.world_model import WorldModelTransport
from rehearsal.serving.client import Endpoint
from rehearsal.serving.wm_router import PolicyRoute
from rehearsal.training.weight_sync import WeightBucket, WeightReceiver, select_bucket
from rehearsal.utils.seeding import isolated_seed

DEFAULT_MODELS = "rehearsal.rollout.models:build_rollout_models"


def _imagined() -> Callable[..., Any]:
    from rehearsal.rollout.imagined import imagined_rollout

    return imagined_rollout


ROLLOUT_FUNCTIONS: dict[str, Callable[[], Any]] = {"imagined": _imagined}


@dataclass(frozen=True)
class RolloutOptions:
    """The rollout keys of a recipe.

    Attributes:
        function: Rollout function, by name or import path.
        bootstrap: Ask the critic for a bootstrap value when the estimator needs it.
        use_sampling_seed: Derive each action request's seed from its branch.
        save_dir: Where workers save their samples each step; ``None`` saves
            nothing.
        videos: Branches per worker and step to record in a video.
        phases: ``rollout.phases``: the models that hold the GPUs together,
            in turn; the first group generates.
        embodiments: Each robot's settings by name, including for a single robot.
    """

    function: str
    bootstrap: bool
    use_sampling_seed: bool
    save_dir: str | None
    videos: int
    phases: tuple[frozenset[str], ...]
    embodiments: Mapping[str, EmbodimentOptions]


def phase_plan(phases: Any) -> tuple[frozenset[str], ...]:
    """Group the validated model names by residency phase."""
    return tuple(map(frozenset, phases))


def _view_size(cfg: Any) -> tuple[int, int] | None:
    # Each embodiment sets its world model's view size; without one, videos
    # keep the observations' own size.
    view_size = cfg.world_model_env.model.image_size
    return None if view_size is None else tuple(map(int, view_size))


def rollout_options(cfg: Any) -> RolloutOptions:
    """Read rollout settings from a recipe."""
    return _rollout_options(EmbodimentConfigs(cfg))


def _rollout_options(robots: EmbodimentConfigs) -> RolloutOptions:
    cfg = robots.run
    rollout = cfg.rollout
    embodiments = {
        name: EmbodimentOptions(
            max_chunks=sub.env.train.max_imagined_chunks_per_episode,
            max_episode_steps=sub.env.train.max_episode_steps,
            video_view_size=_view_size(sub),
            video_fps=sub.world_model.visualization.fps,
        )
        for name, sub in robots.items()
    }
    return RolloutOptions(
        function=rollout.function,
        bootstrap=cfg.algorithm.bootstrap,
        use_sampling_seed=rollout.use_sampling_seed,
        save_dir=rollout.save.dir,
        videos=rollout.save.videos,
        phases=phase_plan(rollout.phases),
        embodiments=embodiments,
    )


def render_device(device: torch.device) -> int:
    """The physical index of ``device`` (simulators render with EGL on it)."""
    index = (device.index or 0) if device.type == "cuda" else 0
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if index < len(visible) and visible[index].strip().isdigit():
        return int(visible[index])
    return index


def _device() -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")
    # The WM host uses index 0 of its visible group. SGLang owns all DP ranks.
    index = (
        0
        if torch.cuda.device_count() == 1 or os.environ.get("REHEARSAL_ENGINE_DEVICES")
        else int(os.environ["LOCAL_RANK"])
    )
    torch.cuda.set_device(index)
    return torch.device("cuda", index)


class RolloutWorker(RewardHost):
    """One rollout GPU.

    Args:
        cfg: The run config.
        models: Builds the models, ``models(cfg, device=, log_dir=, name=, reward_endpoint=)``
            returning :class:`~rehearsal.rollout.models.RolloutModels`; an import
            path.
        rank: This worker's index; by default ``RANK`` (set by the actor
            group).
    """

    role = "rollout"

    def __init__(
        self, cfg: Any, *, models: str = DEFAULT_MODELS, rank: int | None = None
    ) -> None:
        super().__init__(cfg, models, rank)
        self._owned = ExitStack()
        self.options = _rollout_options(self.robots)
        self.env: RolloutEnv | None = None
        self.phases = self.options.phases
        self._generated: (
            tuple[int, list[GroupPlan], list[list[Sample]], Path | None] | None
        ) = None
        # The last step's policy inputs by sample uid, one per chunk.
        self._held: dict[str, list[Mapping[str, Any]]] = {}
        self._receiver: WeightReceiver | None = None

    def init(
        self,
        reward_endpoint: RewardEndpoint = RewardEndpoint(()),
        world_models: Sequence[Endpoint] = (),
        consumers: Sequence[int] = (),
        route: PolicyRoute | None = None,
    ) -> dict[str, Any]:
        """Connect the policy to its world-model workers and reward endpoints."""
        from rehearsal.embodiments import embodiment_for_cfg
        from rehearsal.services import (
            LocalPolicyService,
            RewardService,
            WorldModelClient,
        )

        options = self.options
        self.device = _device()
        self.loop = asyncio.new_event_loop()
        self._owned.callback(self._close_loop)
        spec = ContextSpec.from_config(self.cfg.rollout)
        self.source = build_context_source(spec, self.robots)
        self._owned.callback(self.source.close)
        # OpenPI captures this seed for its own streams. Local workers can
        # share a process, so leave the caller's generators as they were.
        with isolated_seed(int(self.cfg.seed) + self.rank):
            if self.models_path == DEFAULT_MODELS:
                self.models = build_rollout_models(
                    self.robots, device=self.device, reward_endpoint=reward_endpoint
                )
            else:
                build = resolve(self.models_path, registry={}, kind="rollout models")
                self.models = build(
                    self.cfg,
                    device=self.device,
                    log_dir=self._log_dir(),
                    name=f"rollout{self.rank}",
                    reward_endpoint=reward_endpoint,
                )
        models = self.models
        self._owned.callback(models.close)
        services = self.cfg.rollout.services
        self.policy = LocalPolicyService(
            models.policy,
            max_batch=services.policy.max_batch,
            max_delay_s=services.policy.max_delay_ms / 1000,
            device=self.device,
        )
        self._owned.callback(self.policy.close)
        self.world_model = WorldModelClient(
            world_models,
            options=WorldModelTransport.from_config(services.world_model),
            consumers=consumers,
            route=route,
        )
        self._owned.callback(
            lambda: self.loop.run_until_complete(self.world_model.close())
        )
        self.reward = (
            None
            if models.reward is None
            else RewardService(
                models.reward,
                max_batch=services.reward.max_batch,
                max_delay_s=services.reward.max_delay_ms / 1000,
                max_concurrency=services.reward.max_concurrency,
            )
        )
        if self.reward is not None:
            self._owned.callback(self.reward.close)
        self.videos = (
            VideoRecorder(branches=options.videos)
            if options.save_dir and options.videos > 0
            else None
        )
        embodiments = {
            name: EmbodimentRollout(
                options=options.embodiments[name],
                policy_states=functools.partial(
                    embodiment_for_cfg(sub).policy_states, sub
                ),
            )
            for name, sub in self.robots.items()
        }
        self.env = RolloutEnv(
            source=self.source,
            policy=self.policy,
            world_model=self.world_model,
            reward=self.reward,
            embodiments=embodiments,
            bootstrap=options.bootstrap,
            use_sampling_seed=options.use_sampling_seed,
            observers=[] if self.videos is None else [self.videos],
        )
        self._owned.callback(self.env.close)
        self.function = resolve(
            options.function, registry=ROLLOUT_FUNCTIONS, kind="rollout function"
        )
        return {
            "rank": self.rank,
            "device": str(self.device),
            "anchors": len(self.source.anchors()),
            "source_identity": self.source.identity(),
        }

    def _close_loop(self) -> None:
        # A failed branch may stop gather() with siblings still pending.
        # The worker owns the loop and all of these tasks.
        try:
            tasks = asyncio.all_tasks(self.loop)
            for task in tasks:
                task.cancel()
            if tasks:

                async def drain():
                    await asyncio.gather(*tasks, return_exceptions=True)

                self.loop.run_until_complete(drain())
            self.loop.run_until_complete(self.loop.shutdown_asyncgens())
            self.loop.run_until_complete(self.loop.shutdown_default_executor())
        finally:
            self.loop.close()

    # ----- rollout -----

    def generate(
        self, step: int, plans: Sequence[GroupPlan], staging: Path | None
    ) -> dict[str, Any]:
        """Roll out ``plans`` (the first phase, its models awake); one sample
        list per plan, in order, and metrics.

        With later phases the groups are ``None``: the worker keeps them for
        :meth:`run_phase`.
        """
        plans = list(plans)
        metrics: dict[str, float] = {}
        if self.videos is not None:
            self.videos.begin(plans)
        groups = (
            self.loop.run_until_complete(self.function(self.env, plans))
            if plans
            else []
        )
        for service in (self.policy, self.world_model, self.reward):
            if service is not None:
                metrics.update(service.take_metrics())
        if len(self.phases) > 1:
            self._generated = (int(step), plans, groups, staging)
            if self.reward is not None:
                metrics["rollout/waiting_chunks"] = float(self.reward.waiting)
            return {"groups": None, "metrics": metrics}
        metrics.update(self._finish(step, plans, groups, staging))
        self._keep(groups)
        return {"groups": groups, "metrics": metrics}

    def run_phase(self, index: int) -> dict[str, Any]:
        """Run phase ``index`` (after the first; its models awake): the reward
        model's scores every request that waited for it. After the last phase,
        the samples are settled and returned as :meth:`generate` returns them
        in a one-phase plan; before it, the groups are ``None``."""
        last = index == len(self.phases) - 1
        if last:
            # A failed phase drops the step; the next one starts clean.
            (step, plans, groups, staging), self._generated = self._generated, None
            pending, self.env.pending = self.env.pending, {}
        metrics: dict[str, float] = {}
        if REWARD in self.phases[index] and self.reward is not None:
            self.loop.run_until_complete(self.reward.flush())
            metrics.update(self.reward.take_metrics())
        if not last:
            return {"groups": None, "metrics": metrics}
        groups = [
            [settle_sample(s, pending[s.uid]) if s.uid in pending else s for s in group]
            for group in groups
        ]
        metrics.update(self._finish(step, plans, groups, staging))
        self._keep(groups)
        return {"groups": groups, "metrics": metrics}

    def _keep(self, groups: list[list[Sample]]) -> None:
        """Keep the step's policy inputs for :meth:`publish`, in place of the
        previous step's; the samples returned carry none."""
        self._held = {}
        for group in groups:
            for sample in group:
                self._held[sample.uid] = [step.policy_inputs for step in sample.steps]
                for step in sample.steps:
                    step.policy_inputs = None

    def publish(
        self, requests: Mapping[int, Sequence[tuple[str, int]]]
    ) -> dict[int, Any]:
        """Hand the last step's policy inputs to the trainer ranks.

        Args:
            requests: For each trainer rank, the ``(uid, chunk)`` rows it
                trains that this worker holds, in the rank's order.

        Returns:
            For each rank, a :func:`~rehearsal.ray.pool.hold` handle to its rows'
            inputs. The worker keeps nothing afterwards.
        """
        held, self._held = self._held, {}
        return {
            rank: hold([held[uid][chunk] for uid, chunk in keys])
            for rank, keys in requests.items()
        }

    def _finish(
        self,
        step: int,
        plans: list[GroupPlan],
        groups: list[list[Sample]],
        staging: Path | None,
    ) -> dict[str, float]:
        """Sample metrics, and the samples (and video) saved if asked."""
        samples = [sample for group in groups for sample in group]
        metrics = self._sample_metrics(samples)
        if staging is not None:
            started = time.perf_counter()
            directory = rank_directory(staging, self.rank)
            save_samples(
                directory,
                samples,
                info={"step": int(step), "rank": self.rank, "groups": len(plans)},
            )
            if self.videos is not None:
                self.videos.finish(directory, "branches")
            metrics["perf/rollout/save_time"] = time.perf_counter() - started
        return metrics

    @staticmethod
    def _sample_metrics(samples: Sequence[Sample]) -> dict[str, float]:
        metrics = {
            "rollout/branches": float(len(samples)),
            "rollout/chunks": float(sum(sample.length for sample in samples)),
        }
        for name in sorted({sample.embodiment for sample in samples}):
            own = [sample for sample in samples if sample.embodiment == name]
            metrics[f"rollout/{name}/branches"] = float(len(own))
            metrics[f"rollout/{name}/chunks"] = float(sum(s.length for s in own))
        return metrics

    # ----- simulator evaluation (rehearsal/rollout/evaluation.py) -----

    def evaluate(
        self, queue: Any, step: int, settings: dict[str, Any]
    ) -> dict[str, Any]:
        """Run simulator slots on this GPU until ``queue`` is empty.

        Only the policy is woken; the world model and the reward model stay
        as they are (released when colocated). Returns the episode records.
        """
        from rehearsal.embodiments import embodiment_for_cfg
        from rehearsal.rollout.evaluation import EpisodePolicy, run_slots

        started = time.perf_counter()
        self.models.wake_policy()
        woke = time.perf_counter()
        (name,) = self.robots.names
        cfg = self.robots[name]
        embodiment = embodiment_for_cfg(cfg)
        model = self.models.policy

        def predict(observation: dict[str, Any]) -> Any:
            actions, _ = model.predict_action_batch(
                env_obs={
                    **observation,
                    "states": embodiment.policy_states(cfg, observation),
                    EMBODIMENTS: [name],
                },
                mode="eval",
                compute_values=False,
            )
            return actions

        directory = Path(settings["directory"])
        simulators = directory / "simulators"
        simulators.mkdir(parents=True, exist_ok=True)
        device = render_device(self.device)
        simulator_cfg = cfg.env.eval.simulator

        def make(lane: int, start: int) -> Any:
            return embodiment.make_scene_simulator(
                simulator_cfg,
                render_device=device,
                log_path=simulators / f"worker{self.rank}_slot{lane}_{start}.log",
            )

        lock = threading.Lock()
        with (directory / f"worker{self.rank}.log").open("a") as stream:

            def log(line: str) -> None:
                with lock:
                    stream.write(f"{time.strftime('%H:%M:%S')} {line}\n")
                    stream.flush()

            records = run_slots(
                queue,
                make,
                EpisodePolicy(predict, self.device),
                slots=int(settings["slots"]),
                replan_steps=int(settings["replan_steps"]),
                attempts=int(settings["attempts"]),
                log=log,
            )
        for item in records:
            item["worker"] = self.rank
        return {
            "records": records,
            "metrics": {
                "perf/eval/wake_time": woke - started,
                "perf/eval/worker_time": time.perf_counter() - started,
            },
        }

    # ----- residency and weights -----

    def sleep(self, models: Sequence[str] | None = None) -> None:
        """Free this GPU of ``models`` (``None``: all, for training). Reward
        requests wait from now until the reward model wakes."""
        models = ALL_MODELS if models is None else models
        if REWARD in models and self.reward is not None:
            self.reward.awake = False
        self.models.sleep(models)

    def wake(self, models: Sequence[str] | None = None) -> None:
        """Bring ``models`` back (``None``: all); an awake reward model scores
        requests as they come."""
        models = ALL_MODELS if models is None else models
        self.models.wake(models)
        if REWARD in models and self.reward is not None:
            self.reward.awake = True

    def set_policy_version(self, version: int) -> None:
        """The weight version stamped on new chunks (the weight sync sets it)."""
        self.policy.version = int(version)

    def policy_checksum(self) -> float:
        """Sum of the policy's parameters (float64), to compare with the
        trainer's ``parameter_checksum`` after a sync."""
        return float(
            sum(
                p.detach().double().sum().item()
                for p in self.models.policy.parameters()
            )
        )

    # ----- weight sync (rehearsal/training/weight_sync.py) -----

    def begin_weight_sync(self) -> None:
        self._receiver = WeightReceiver(self.models.policy)

    def receive_weight_bucket(self, buckets: Sequence[WeightBucket | None]) -> None:
        """Copy this round's bucket: the one on this GPU, or the one sent."""
        self._receiver.apply(select_bucket(buckets, self.device))

    def end_weight_sync(self) -> int:
        """Check the sync is complete and adopt its weight version."""
        receiver, self._receiver = self._receiver, None
        version = receiver.finish()
        self.set_policy_version(version)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return version

    def shutdown(self) -> None:
        """Release everything this worker started; safe to call repeatedly."""
        self.env = None
        try:
            self._owned.close()
        finally:
            self.stop_reward_server()
