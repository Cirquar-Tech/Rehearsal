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

"""Rollout workers as Ray actors on an explicitly owned CPU Ray cluster.

Run with ``bash scripts/run_ray_tests.sh``, which starts a private cluster for
it and sets ``RAY_ADDRESS``; the test never discovers or joins a cluster on its
own.
"""

import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.ray
ray = pytest.importorskip("ray")

if "RAY_ADDRESS" not in os.environ:
    pytest.skip("set RAY_ADDRESS to an owned CPU Ray cluster", allow_module_level=True)

from _fakes.recipe import on_defaults, rollout_reward  # noqa: E402

from rehearsal.embodiment_config import resolve_config  # noqa: E402
from rehearsal.ray.actor_group import ActorGroup  # noqa: E402
from rehearsal.ray.placement import create_placement  # noqa: E402
from rehearsal.ray.pool import LocalWorkers, RayWorkers, fetch  # noqa: E402
from rehearsal.rollout.manager import RolloutManager  # noqa: E402
from rehearsal.rollout.storage import load_step  # noqa: E402
from rehearsal.rollout.worker import RolloutWorker  # noqa: E402
from rehearsal.rollout.world_model_worker import WorldModelWorker  # noqa: E402

TESTS = Path(__file__).resolve().parents[1]
MODELS = "_fakes.rollout:build_models"


@pytest.fixture(scope="module")
def connected():
    ray.init(address=os.environ["RAY_ADDRESS"], namespace="rehearsal-ray-test")
    yield
    ray.shutdown()


def _cfg(tmp_path):
    cfg = on_defaults(
        {
            "embodiments": {"realworld": {}},
            "env": {
                "train": {
                    "env_type": "realworld",
                    "max_imagined_chunks_per_episode": 3,
                }
            },
            "algorithm": {"rollout_epoch": 2},
            "world_model_env": {"total_num_envs": 6, "model": {}},
            "reward_model": rollout_reward(),
            "world_model": {"seed": 5},
            "runner": {"logger": {"log_path": str(tmp_path / "logs")}},
            "rollout": {
                "context": {
                    "source": "_fakes.rollout:FakeSource",
                    "source_args": {"anchors": 8},
                },
                "save": {"dir": str(tmp_path / "rollouts")},
            },
        },
        algorithm="ppo",
    )
    return resolve_config(cfg)


def _published(manager, result, *, refs=False):
    """Every row's policy inputs of a step, as two trainer ranks fetch them;
    with ``refs``, every handle must be an object reference."""
    assert all(step.policy_inputs is None for s in result.samples for step in s.steps)
    keys = [(s.uid, chunk) for s in result.samples for chunk in range(s.length)]
    halves = [keys[::2], keys[1::2]]
    inputs = {}
    for rank_keys, parts in zip(halves, manager.publish(halves), strict=True):
        assert not refs or all(isinstance(h, ray.ObjectRef) for _, h in parts)
        values = fetch([handle for _, handle in parts])
        for (positions, _), held in zip(parts, values, strict=True):
            for position, value in zip(positions, held, strict=True):
                inputs[rank_keys[position]] = value
    assert len(inputs) == len(keys)
    return inputs


def _same(a, b) -> bool:
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    return bool((a == b).all())


def test_actors_roll_out_what_in_process_workers_do(connected, tmp_path):
    cfg = _cfg(tmp_path)
    placement = create_placement(3, bundle={"CPU": 2})
    group = wm = None
    try:
        group = ActorGroup(
            ray.remote(RolloutWorker),
            placement,
            placement.bundles,
            num_cpus=1,
            env={"PYTHONPATH": os.pathsep.join([str(TESTS.parent), str(TESTS)])},
            args=(cfg,),
            kwargs={"models": MODELS},
        )
        wm = ActorGroup(
            ray.remote(WorldModelWorker),
            placement,
            placement.bundles[:2],
            num_cpus=1,
            env={"PYTHONPATH": os.pathsep.join([str(TESTS.parent), str(TESTS)])},
            args=(cfg,),
            kwargs={"models": MODELS},
        )
        manager = RolloutManager(cfg, RayWorkers(group), world_models=RayWorkers(wm))
        infos = manager.init_workers()
        assert [info["rank"] for info in infos] == [0, 1, 2]
        remote, published = [], []
        for step in (0, 1):
            remote.append(manager.generate(step))
            # The inputs stay on the actors until a rank fetches them.
            published.append(_published(manager, remote[-1], refs=True))
        manager.shutdown()
    finally:
        if group is not None:
            group.kill()
        if wm is not None:
            wm.kill()
        placement.remove()

    local_cfg = _cfg(tmp_path / "local")
    local = RolloutManager(
        local_cfg,
        LocalWorkers(
            [RolloutWorker(local_cfg, models=MODELS, rank=r) for r in range(3)]
        ),
    )
    local.init_workers()
    try:
        expected, local_inputs = [], []
        for step in (0, 1):
            expected.append(local.generate(step))
            local_inputs.append(_published(local, expected[-1]))
    finally:
        local.shutdown()
    for got, want in zip(remote, expected, strict=True):
        # PPO: 2 rounds of 6 branches, groups of one, bootstrapped by the critic.
        assert len(got.samples) == 12
        assert [s.uid for s in got.samples] == [s.uid for s in want.samples]
        assert [s.score for s in got.samples] == [s.score for s in want.samples]
        assert [s.metadata["anchor"] for s in got.samples] == [
            s.metadata["anchor"] for s in want.samples
        ]
        assert all(
            s.bootstrap_value is not None
            for s in got.samples
            if s.end.value != "terminated"
        )
    for got, want in zip(published, local_inputs, strict=True):
        assert got.keys() == want.keys()
        assert all(_same(got[key], want[key]) for key in got)
    saved = load_step(tmp_path / "rollouts", 1)
    assert [s.uid for s in saved] == [s.uid for s in remote[1].samples]
    # The saved samples carry the inputs the ranks fetched.
    for sample in saved:
        for chunk, step in enumerate(sample.steps):
            assert _same(step.policy_inputs, published[1][(sample.uid, chunk)])


def test_external_plugins_on_separate_actors(connected, tmp_path):
    """Build through the real registries on two actors in the same CPU bundle."""
    cfg = _cfg(tmp_path)
    cfg.embodiments.realworld.actor.model = {
        "model_type": "_fakes.plugins:PolicyBackend",
        "model_path": "",
    }
    cfg.embodiments.realworld.world_model_env.model = {
        "model_type": "_fakes.plugins:CounterBackend",
        "precision": "fp32",
        "image_size": None,
    }
    cfg.embodiments.realworld.reward_model = {"type": "_fakes.plugins:LocalReward"}
    cfg.rollout.phases = [["policy", "world_model"], ["reward"]]
    placement = create_placement(1, bundle={"CPU": 2})
    groups = []
    try:
        for worker in (RolloutWorker, WorldModelWorker):
            groups.append(
                ActorGroup(
                    ray.remote(worker),
                    placement,
                    placement.bundles,
                    num_cpus=1,
                    env={
                        "PYTHONPATH": os.pathsep.join([str(TESTS.parent), str(TESTS)])
                    },
                    args=(cfg,),
                )
            )
        manager = RolloutManager(
            cfg, RayWorkers(groups[0]), world_models=RayWorkers(groups[1])
        )
        manager.init_workers()
        try:
            assert manager.serving_plan is None
            for step in (0, 1):
                result = manager.generate(step)
                assert len(result.samples) == 12
                assert result.metrics["perf/rollout/reward/run_time"] >= 0
                manager.sleep()
        finally:
            manager.shutdown()
    finally:
        for group in reversed(groups):
            group.kill()
        placement.remove()
