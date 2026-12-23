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

"""Trainer ranks and rollout workers as Ray actors: train, then sync weights.

Run with ``RAY_ADDRESS`` pointing at a CPU cluster you started for this test
with ``tests/`` on its ``PYTHONPATH``; the test never discovers or joins a
cluster on its own.
"""

import os

import pytest

pytestmark = pytest.mark.ray
ray = pytest.importorskip("ray")

if "RAY_ADDRESS" not in os.environ:
    pytest.skip("set RAY_ADDRESS to an owned CPU Ray cluster", allow_module_level=True)

import torch  # noqa: E402
from _fakes.algorithm import loss_config  # noqa: E402
from _fakes.recipe import algorithm_config, on_defaults  # noqa: E402
from _fakes.toy_policy import ACTION, CHUNK, DIM, ToyPolicy  # noqa: E402

from rehearsal.embodiment_config import resolve_config  # noqa: E402
from rehearsal.ray.actor_group import ActorGroup  # noqa: E402
from rehearsal.ray.placement import create_placement  # noqa: E402
from rehearsal.ray.pool import RayWorkers  # noqa: E402
from rehearsal.rollout.sample import ChunkStep, Sample  # noqa: E402
from rehearsal.rollout.worker import RolloutWorker  # noqa: E402
from rehearsal.training.actor import TrainActor, TrainerSpec  # noqa: E402
from rehearsal.training.advantages import compute_advantages  # noqa: E402
from rehearsal.training.batch import collate, rank_plans, sample_inputs  # noqa: E402
from rehearsal.training.fsdp import OptimConfig  # noqa: E402
from rehearsal.training.weight_sync import sync_weights  # noqa: E402


@pytest.fixture(scope="module")
def connected():
    ray.init(address=os.environ["RAY_ADDRESS"], namespace="rehearsal-ray-test")
    yield
    ray.shutdown()


def _plans():
    """One update of toy samples for two ranks: each rank's plan and parts."""
    generator = torch.Generator().manual_seed(0)
    model = ToyPolicy(seed=0, mixed=True)
    samples = []
    for branch in range(8):
        inputs = {
            "x": torch.randn(DIM, generator=generator),
            "target": torch.randn(CHUNK, ACTION, generator=generator),
        }
        with torch.no_grad():
            out = model({key: value[None] for key, value in inputs.items()})
        step = ChunkStep(
            policy_inputs=inputs,
            actions=torch.zeros(CHUNK, ACTION),
            logprob=out["logprobs"].sum().float(),
            value=out["values"][0],
            reward=float(torch.rand((), generator=generator)),
            terminated=True,
            truncated=False,
            policy_version=0,
        )
        samples.append(
            Sample(f"b{branch}", (branch,), 0, 0, [step], embodiment="realworld")
        )
    advantages = compute_advantages(samples, algorithm_config("gae"), critic=True)
    plans = rank_plans(
        collate(advantages, ("realworld",)),
        branches_per_step=4,
        update_epochs=1,
        world_size=2,
        micro_batch_rows=2,
        reduction="chunk_mean",
        seed=0,
    )
    return [
        (plan, [(list(range(len(plan.keys))), sample_inputs(samples, plan.keys))])
        for plan in plans
    ]


def test_trained_weights_reach_every_rollout_worker(connected, tmp_path):
    spec = TrainerSpec(
        embodiments=("realworld",),
        backend="_fakes.toy_policy:ToyBackend",
        model_cfg={"seed": 0, "mixed": True, "add_value_head": True},
        optim=OptimConfig(
            groups={"policy": ("actor", 1e-2), "critic": ("critic", 1e-2)}
        ),
        loss=loss_config(critic=True),
        gradient_checkpointing=False,
        reshard_after_forward=True,
        sharding="full_shard",
        seed=42,
        float32_matmul_precision="high",
    )
    cfg = on_defaults(
        {
            "embodiments": {"realworld": {}},
            "env": {
                "train": {"env_type": "realworld", "max_imagined_chunks_per_episode": 2}
            },
            "algorithm": {"rollout_epoch": 1},
            "world_model_env": {"total_num_envs": 2, "model": {}},
            "world_model": {"seed": 0},
            "actor": {"model": {"seed": 0, "mixed": True}},
            "runner": {"logger": {"log_path": str(tmp_path)}},
            "rollout": {"context": {"source": "_fakes.rollout:FakeSource"}},
        },
        algorithm="ppo",
    )
    cfg = resolve_config(cfg)
    placement = create_placement(4, bundle={"CPU": 1})
    groups = []
    try:
        trainers = ActorGroup(
            ray.remote(TrainActor),
            placement,
            placement.bundles[:2],
            env={"GLOO_SOCKET_IFNAME": "lo"},
            args=(spec,),
        )
        groups.append(trainers)
        rollouts = ActorGroup(
            ray.remote(RolloutWorker),
            placement,
            placement.bundles[2:],
            args=(cfg,),
            kwargs={"models": "_fakes.rollout:build_toy_models"},
        )
        groups.append(rollouts)
        trainer_pool, rollout_pool = RayWorkers(trainers), RayWorkers(rollouts)
        trainer_pool.each("init", [()] * 2)
        rollout_pool.each("init", [()] * 2)
        before = rollout_pool.each("policy_checksum", [()] * 2)
        trainer_pool.each("train", _plans())
        trained = trainer_pool.each("parameter_checksum", [()] * 2)
        assert trained[0] == trained[1] and before[0] != trained[0]

        metrics = sync_weights(
            trainer_pool,
            rollout_pool,
            version=1,
            transport="tensors",
            bucket_size=256,
            trainable_only=False,
        )
        assert metrics["perf/sync_buckets"] > 1
        assert rollout_pool.each("policy_checksum", [()] * 2) == trained

        # Later syncs may send only the trainable parameters.
        trainer_pool.each("train", _plans())
        trained = trainer_pool.each("parameter_checksum", [()] * 2)
        sync_weights(
            trainer_pool,
            rollout_pool,
            version=2,
            transport="tensors",
            bucket_size=1 << 20,
            trainable_only=True,
        )
        assert rollout_pool.each("policy_checksum", [()] * 2) == trained
        rollout_pool.each("shutdown", [()] * 2)
        trainer_pool.each("shutdown", [()] * 2)
    finally:
        for group in groups:
            group.kill()
        placement.remove()
