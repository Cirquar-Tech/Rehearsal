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

"""Training: the synchronous loop on Ray actors (``train.sh`` runs this).

    python -m rehearsal.cli.train --config-dir examples --config-name <example> [overrides...]

It builds separate trainer, policy and world-model actors (``actor.ranks``,
``rollout.workers``), sharing the GPUs, and runs
:func:`rehearsal.training.loop.train`. With ``rollout.load_dir`` nothing rolls
out: the run trains from rollouts saved earlier (``train_only``). With
``RAY_ADDRESS`` set the run joins that cluster; otherwise it starts one of its
own that stops with it. Step metrics go to ``<log_path>/metrics.jsonl`` and the
backends of ``runner.logger`` (:mod:`rehearsal.training.metrics`); the resolved
recipe is saved as ``<log_path>/config.yaml`` and each robot's settings as
``<log_path>/config.<embodiment>.yaml``. With ``runner.eval_at_start``
or ``runner.imagined_eval_interval`` the rollout workers evaluate the policy
in the simulator (:mod:`rehearsal.rollout.evaluation`); results go to
``<log_path>/eval``.
"""

from __future__ import annotations

import signal
from pathlib import Path
from typing import Any

import hydra
from omegaconf import OmegaConf

from rehearsal.rollout.worker import DEFAULT_MODELS
from rehearsal.utils.logging import get_logger

_LOGGER = get_logger()


def run_training(cfg: Any, *, models: str = DEFAULT_MODELS) -> list[dict[str, float]]:
    """Build the actors of ``cfg`` and run the loop; returns each step's metrics."""
    from rehearsal.embodiment_config import save_configs
    from rehearsal.training.actor import trainer_spec
    from rehearsal.training.loop import loop_options
    from rehearsal.training.metrics import metric_writer

    options = loop_options(cfg)
    trainer = trainer_spec(cfg, algorithm_cfg=options.algorithm)

    log_path = Path(str(cfg.runner.logger.log_path))
    save_configs(cfg, log_path)
    # If enabled, W&B authenticates here before any model loads.
    writer = metric_writer(cfg)
    failed = True
    try:
        history = _run(cfg, options, trainer, writer, models)
        failed = False
        return history
    finally:
        writer.close(failed=failed)


def _run(
    cfg: Any, options: Any, trainer: Any, writer: Any, models: str
) -> list[dict[str, float]]:
    import ray

    from rehearsal.cli.ray_session import init_ray
    from rehearsal.ray.actor_group import ActorGroup
    from rehearsal.ray.deployment import (
        close_deployment,
        layout,
        rollout_groups,
        write_deployment,
    )
    from rehearsal.ray.pool import RayWorkers
    from rehearsal.training.actor import TrainActor
    from rehearsal.training.loop import SavedRollouts, train

    load_dir = cfg.rollout.load_dir
    plan = None
    if options.evaluates:
        if load_dir:
            raise ValueError(
                "Training from saved rollouts has no rollout workers to evaluate "
                "with; set runner.eval_at_start=false and "
                "runner.imagined_eval_interval=0."
            )
        # Checked before any model loads.
        from rehearsal.embodiment_config import EmbodimentConfigs
        from rehearsal.embodiments import embodiment_for_cfg

        member = EmbodimentConfigs(cfg).first
        plan = embodiment_for_cfg(member).scene_plan(member)
        _LOGGER.info(
            "evaluation: %d episodes, %d simulators per rollout GPU",
            len(plan.episodes),
            plan.slots_per_gpu,
        )
    init_ray("rehearsal_tr_")
    placement = manager = evaluator = None
    groups: list[Any] = []
    try:
        gpus = int(ray.cluster_resources().get("GPU", 0))
        slots = layout(cfg, gpus, training=True, colocated=options.colocated)
        ranks = len(slots.trainers)
        placement = slots.reserve(gpus, cfg.rollout.placement.timeout_seconds)
        slots.check_devices(placement.bundles)
        trainer_bundles = [placement.bundles[i] for i in slots.trainers]
        _LOGGER.info("trainers: %s", _placed(trainer_bundles))
        if slots.policy:
            _LOGGER.info(
                "policy slots: %s, world model slots: %s",
                slots.policy,
                slots.world_model,
            )
        share = 0.5 if slots.shared else 1
        trainers = ActorGroup(
            ray.remote(TrainActor),
            placement,
            trainer_bundles,
            num_gpus=share if gpus else 0,
            num_cpus=1 if gpus else share,
            args=(trainer,),
        )
        groups.append(trainers)
        trainer_pool = RayWorkers(trainers)
        _LOGGER.info(
            "trainers ready: %s", _summary(trainer_pool.each("init", [()] * ranks))
        )
        if slots.shared:
            # The rollout models load next, on the same GPUs, and a reward
            # server takes its memory before it releases it. The first weight
            # sync brings the trainers back.
            trainer_pool.each("sleep", [()] * ranks)
        if load_dir:
            from rehearsal.policies import get_policy_backend

            source = SavedRollouts(
                str(load_dir),
                embodiments=options.embodiments,
                validate_input=get_policy_backend(
                    trainer.backend
                ).validate_replay_input,
            )
            rollout_pool = None
        else:
            source = manager = rollout_groups(cfg, models, slots, placement, groups)
            rollout_pool = manager.workers
            _LOGGER.info("rollout workers ready: %s", _summary(manager.init_workers()))
            if plan is not None:
                from rehearsal.rollout.evaluation import SceneEvaluator, ray_queue

                evaluator = SceneEvaluator(
                    plan,
                    rollout_pool,
                    Path(str(cfg.runner.logger.log_path)) / "eval",
                    queue=ray_queue,
                )
        write_deployment(cfg, slots, placement, manager, trainer_pool, phase="ready")
        history = train(
            options,
            trainer_pool,
            source,
            rollout_pool,
            log=_LOGGER.info,
            metrics=writer,
            evaluator=evaluator,
            policy_home=slots.policy_home,
            trainer_nodes=slots.trainer_nodes(placement.bundles),
        )
        write_deployment(cfg, slots, placement, manager, trainer_pool, phase="finished")
        trainer_pool.each("shutdown", [()] * ranks)
        return history
    finally:
        close_deployment(manager, groups, placement)


def _placed(bundles: Any) -> str:
    """Where ``bundles`` are, node by node: ``10.0.0.1 GPU 0,1; ...``."""
    nodes: dict[str, list[str]] = {}
    for bundle in bundles:
        nodes.setdefault(bundle.node_ip, []).extend(bundle.device_ids)
    return "; ".join(
        f"{node} GPU {','.join(devices) or '-'}" for node, devices in nodes.items()
    )


def _summary(infos: list[dict[str, Any]]) -> str:
    """The ranks' ``init`` reports as one line: their count and what rank 0
    reported (every rank builds the same thing)."""
    fields = [f"{len(infos)} ranks"]
    for key, value in infos[0].items():
        if key != "rank":
            fields.append(f"{key}={value}")
    return ", ".join(fields)


def _raise_exit(signum: int, _frame: Any) -> None:
    raise SystemExit(128 + signum)


@hydra.main(version_base="1.1", config_path="../../configs", config_name=None)
def main(cfg) -> None:
    from rehearsal.config import (
        validate_model_based_cfg,
        warn_if_run_produces_no_artifacts,
    )
    from rehearsal.utils.logging import setup_logging

    setup_logging()
    # A terminated run still stops its workers and closes its metric run.
    signal.signal(signal.SIGTERM, _raise_exit)
    OmegaConf.set_struct(cfg, True)
    cfg = validate_model_based_cfg(cfg)
    warn_if_run_produces_no_artifacts(cfg.runner)
    run_training(cfg)


if __name__ == "__main__":
    main()
