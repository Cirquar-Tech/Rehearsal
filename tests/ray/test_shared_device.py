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


"""Opt-in CUDA test against an already running, isolated single-GPU cluster.

Set REHEARSAL_TEST_SHARED_GPU=1 and RAY_ADDRESS=host:port. The cluster must
have the repository and tests/ on PYTHONPATH. No optimizer step runs.
"""

import os
from contextlib import ExitStack

import pytest
import ray
from _fakes import shared_device
from _fakes.algorithm import loss_config
from _fakes.rollout import PLANS, rollout_cfg

from rehearsal.ray.actor_group import ActorGroup
from rehearsal.ray.deployment import layout, rollout_groups
from rehearsal.ray.pool import RayWorkers
from rehearsal.rollout import worker, world_model_worker
from rehearsal.training.actor import TrainerSpec
from rehearsal.training.fsdp import OptimConfig
from rehearsal.training.weight_sync import sync_weights

pytestmark = pytest.mark.ray


@pytest.fixture
def isolated_gpu():
    address = os.environ.get("RAY_ADDRESS", "")
    if os.environ.get("REHEARSAL_TEST_SHARED_GPU") != "1" or ":" not in address:
        pytest.skip("requires explicit opt-in and the address of an owned GPU cluster")
    ray.init(address=address, namespace="rehearsal-shared-device")
    try:
        resources = ray.cluster_resources()
        if resources.get("GPU") != 1 or sum(n["Alive"] for n in ray.nodes()) != 1:
            pytest.skip("requires one isolated Ray node with a single GPU")
        if resources.get("CPU", 0) < 3:
            pytest.skip("the three actors require at least three CPUs")
        yield
    finally:
        ray.shutdown()


def test_three_actors_share_one_device(isolated_gpu, tmp_path, monkeypatch):
    cfg = rollout_cfg(tmp_path, srt=True, phases=PLANS["after_generation"])
    cfg.actor.ranks = 1
    cfg.embodiments.realworld.reward_model.server.urls = ["http://unused.invalid"]
    plan = layout(cfg, 1, training=True, colocated=True)
    assert plan.trainers == plan.policy == plan.world_model == (0,)
    # Add observable process and device identities to the production actors.
    monkeypatch.setattr(worker, "RolloutWorker", shared_device.Policy)
    monkeypatch.setattr(world_model_worker, "WorldModelWorker", shared_device.World)
    spec = TrainerSpec(
        embodiments=("realworld",),
        backend="_fakes.toy_policy:ToyBackend",
        model_cfg={"seed": 0, "mixed": False, "add_value_head": False},
        optim=OptimConfig(groups={"policy": ("actor", 1e-2)}),
        loss=loss_config(critic=False),
        gradient_checkpointing=False,
        reshard_after_forward=True,
        sharding="no_shard",
        seed=42,
        float32_matmul_precision="high",
        timeout_minutes=2,
    )
    groups = []
    with ExitStack() as cleanup:
        placement = plan.reserve(gpus=1, timeout_s=60)
        cleanup.callback(placement.remove)
        cleanup.callback(lambda: [group.kill() for group in reversed(groups)])
        group = ActorGroup(
            ray.remote(shared_device.Trainer),
            placement,
            placement.bundles,
            num_gpus=0.5,
            args=(spec,),
        )
        groups.append(group)
        trainer = RayWorkers(group)
        trainer.each("init", [()])
        cleanup.callback(trainer.each, "shutdown", [()])
        expected = trainer.each("parameter_checksum", [()])
        trainer.each("sleep", [()])
        manager = rollout_groups(
            cfg, "_fakes.shared_device:build_models", plan, placement, groups
        )
        cleanup.callback(manager.shutdown)
        manager.init_workers()
        policy, world = manager.workers, manager.world_models
        identities = [p.each("identity", [()])[0] for p in (trainer, policy, world)]
        assert len({pid for pid, _ in identities}) == 3
        assert len({uuid for _, uuid in identities}) == 1
        assert policy.each("policy_checksum", [()]) != expected
        for step in (1, 2):
            sync = sync_weights(
                trainer,
                policy,
                version=step,
                transport="cuda_ipc",
                bucket_size=256,
                trainable_only=step > 1,
            )
            assert sync["perf/sync_buckets"] > 1
            assert policy.each("policy_checksum", [()]) == pytest.approx(expected)
            trainer.each("sleep", [()])
            result = manager.generate(step)
            assert len(result.samples) == 8
            assert result.metrics["perf/rollout/world_model/items"] > 0
            assert result.metrics["rollout/waiting_chunks"] > 0
            manager.sleep()
            assert policy.each("offloaded", [()]) == [True]
            assert world.each("residency", [()]) == [
                (["reload", "offload"] * step, False)
            ]
            keys = []
            for sample in result.samples:
                for i, chunk in enumerate(sample.steps):
                    assert chunk.policy_inputs is None and chunk.policy_version == step
                    keys.append((sample.uid, i))
            parts = manager.publish([keys])[0]
            assert parts and all(isinstance(ref, ray.ObjectRef) for _, ref in parts)
            assert trainer.each("fetch_rows", [(parts,)]) == [len(keys)]
