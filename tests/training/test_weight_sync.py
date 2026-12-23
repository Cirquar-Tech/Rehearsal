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

"""Trainer-to-rollout weight sync: buckets, the driver's rounds, FSDP2 ranks
on CPU, and CUDA IPC across processes (on a GPU)."""

import io
import os
import tempfile
import uuid

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from _fakes.algorithm import loss_config
from _fakes.recipe import named_run, on_defaults
from _fakes.toy_policy import ToyPolicy
from omegaconf import OmegaConf

from rehearsal.embodiment_config import resolve_config
from rehearsal.ray.pool import LocalWorkers
from rehearsal.rollout.worker import RolloutWorker
from rehearsal.training.actor import TrainActor, TrainerSpec
from rehearsal.training.fsdp import OptimConfig
from rehearsal.training.weight_sync import (
    WeightReceiver,
    WeightSender,
    select_bucket,
    sync_weights,
)


class Model(torch.nn.Module):
    """fp32 and bf16 trainable parameters, a frozen one and a buffer."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.linear = torch.nn.Linear(5, 3)
        self.bf16 = torch.nn.Parameter(
            torch.randn(4, 2, generator=generator).bfloat16()
        )
        self.frozen = torch.nn.Parameter(
            torch.randn(6, generator=generator), requires_grad=False
        )
        self.register_buffer("steps", torch.arange(3) + seed)
        with torch.no_grad():
            self.linear.weight.copy_(torch.randn(3, 5, generator=generator))
            self.linear.bias.copy_(torch.randn(3, generator=generator))


def _send(model, *, bucket_size=1 << 20, version=3, trainable_only=False):
    sender = WeightSender(
        model,
        transport="tensors",
        bucket_size=bucket_size,
        version=version,
        device=torch.device("cpu"),
        publish=True,
        trainable_only=trainable_only,
    )
    return [sender.export(index) for index in range(sender.total)]


@pytest.mark.parametrize("bucket_size", [1, 1 << 20])
def test_a_full_sync_copies_every_parameter_bit_for_bit(bucket_size):
    source, target = Model(1), Model(2)
    buckets = _send(source, bucket_size=bucket_size)
    assert len(buckets) == (4 if bucket_size == 1 else 1)
    receiver = WeightReceiver(target)
    for bucket in buckets:
        receiver.apply(select_bucket([bucket, None], torch.device("cpu")))
    assert receiver.finish() == 3
    for name, value in source.named_parameters():
        assert torch.equal(dict(target.named_parameters())[name], value), name
        assert dict(target.named_parameters())[name].dtype == value.dtype
    # Buffers are not weights the trainer changes.
    assert torch.equal(target.steps, torch.arange(3) + 2)


def test_a_trainable_only_sync_leaves_frozen_parameters_alone():
    source, target = Model(1), Model(2)
    (bucket,) = _send(source, trainable_only=True)
    assert {slot.name for slot in bucket.slots} == {
        "linear.weight",
        "linear.bias",
        "bf16",
    }
    receiver = WeightReceiver(target)
    receiver.apply(bucket)
    assert receiver.finish() == 3
    assert torch.equal(target.linear.weight, source.linear.weight)
    assert torch.equal(target.frozen, Model(2).frozen)


def test_the_receiver_rejects_what_does_not_fit():
    source = Model(1)
    (bucket,) = _send(source)
    with pytest.raises(ValueError, match=r"sent bf16\S* .*the policy has None"):
        WeightReceiver(torch.nn.Linear(5, 3)).apply(bucket)
    wide, narrow = torch.nn.Module(), torch.nn.Module()
    wide.linear, narrow.linear = torch.nn.Linear(5, 3), torch.nn.Linear(5, 2)
    with pytest.raises(ValueError, match=r"linear.weight \(3, 5\).*has \(2, 5\)"):
        WeightReceiver(narrow).apply(_send(wide)[0])
    receiver = WeightReceiver(Model(2))
    receiver.apply(_send(source, version=3, bucket_size=1)[0])
    with pytest.raises(ValueError, match="did not send"):
        receiver.finish()


def test_bucket_selection():
    (bucket,) = _send(Model(1))
    assert select_bucket([None, bucket], torch.device("cpu")) is bucket


class StubTrainer:
    """A trainer rank without torch.distributed: its module is already full."""

    def __init__(self, module, rank, fail_on=None):
        self.module, self.rank, self.fail_on = module, rank, fail_on
        self.ended = 0

    def begin_weight_sync(self, version, transport, bucket_size, trainable_only):
        self.sender = WeightSender(
            self.module,
            transport=transport,
            bucket_size=bucket_size,
            version=version,
            device=torch.device("cpu"),
            publish=self.rank == 0,
            trainable_only=trainable_only,
        )
        return self.sender.total

    def export_weight_bucket(self, index):
        if index == self.fail_on:
            raise RuntimeError("export failed")
        return self.sender.export(index)

    def end_weight_sync(self):
        self.ended += 1
        self.sender.release()


def _rollout_cfg(tmp_path):
    cfg = on_defaults(
        {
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
    return resolve_config(named_run(cfg))


def test_sync_weights_reaches_every_rollout_policy(tmp_path):
    cfg = _rollout_cfg(tmp_path)
    trained = ToyPolicy(seed=0, mixed=True)
    trainers = LocalWorkers([StubTrainer(trained, rank) for rank in range(2)])
    workers = [
        RolloutWorker(cfg, models="_fakes.rollout:build_toy_models", rank=rank)
        for rank in range(2)
    ]
    for worker in workers:
        worker.init()
    try:
        assert not torch.equal(
            workers[0].models.policy.head.weight, trained.head.weight
        )
        metrics = sync_weights(
            trainers,
            LocalWorkers(workers),
            version=7,
            transport="tensors",
            bucket_size=64,
            trainable_only=False,
        )
        assert metrics["perf/sync_buckets"] > 1
        for worker in workers:
            policy = worker.models.policy
            for name, value in trained.named_parameters():
                assert torch.equal(dict(policy.named_parameters())[name], value), name
            assert worker.policy.version == 7
        assert all(trainer.ended == 1 for trainer in trainers.workers)
    finally:
        for worker in workers:
            worker.shutdown()


def test_a_failed_round_still_frees_the_trainer_buckets(tmp_path):
    cfg = _rollout_cfg(tmp_path)
    trained = ToyPolicy(seed=0, mixed=True)
    trainers = LocalWorkers([StubTrainer(trained, 0, fail_on=1)])
    worker = RolloutWorker(cfg, models="_fakes.rollout:build_toy_models", rank=0)
    worker.init()
    try:
        with pytest.raises(RuntimeError, match="export failed"):
            sync_weights(
                trainers,
                LocalWorkers([worker]),
                version=1,
                transport="tensors",
                bucket_size=64,
                trainable_only=False,
            )
        assert trainers.workers[0].ended == 1
    finally:
        worker.shutdown()


def _spec(mixed: bool) -> TrainerSpec:
    return TrainerSpec(
        backend="_fakes.toy_policy:ToyBackend",
        embodiments=("robodojo",),
        model_cfg={"seed": 0, "mixed": mixed, "add_value_head": True},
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


def _export_worker(rank, init_method, out, mixed, bucket_size):
    # A gloo job of CPU ranks: on a GPU host the trainer would otherwise put
    # its shards on CUDA, which gloo cannot reduce (the ranks crash).
    os.environ.update(
        RANK=str(rank),
        WORLD_SIZE="2",
        LOCAL_RANK=str(rank),
        GLOO_SOCKET_IFNAME="lo",
        CUDA_VISIBLE_DEVICES="",
    )
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=2)
    actor = TrainActor(_spec(mixed))
    actor.init()
    total = actor.begin_weight_sync(5, "tensors", bucket_size, False)
    buckets = [actor.export_weight_bucket(index) for index in range(total)]
    actor.end_weight_sync()
    full = {name: t.detach().clone() for name, t in actor.engine.iter_full_parameters()}
    if rank == 0:
        torch.save({"buckets": buckets, "full": full}, out)
    else:
        assert all(bucket is None for bucket in buckets)
    actor.shutdown()


@pytest.mark.distributed
@pytest.mark.parametrize("mixed,bucket_size", [(False, 1), (True, 1 << 20)])
def test_sharded_trainer_ranks_send_full_parameters(tmp_path, mixed, bucket_size):
    out = str(tmp_path / "sync.pt")
    init = f"file://{tempfile.gettempdir()}/rehearsal_sync_{uuid.uuid4().hex}"
    mp.spawn(_export_worker, args=(init, out, mixed, bucket_size), nprocs=2)
    result = torch.load(out, weights_only=False)
    target = ToyPolicy(seed=100, mixed=mixed)
    receiver = WeightReceiver(target)
    for bucket in result["buckets"]:
        receiver.apply(bucket)
    assert receiver.finish() == 5
    for name, value in target.named_parameters():
        assert torch.equal(value, result["full"][name]), name
        # The trainer's own initial weights: seed 0, not the rollout's 100.
        assert torch.equal(
            value, dict(ToyPolicy(seed=0, mixed=mixed).named_parameters())[name]
        )


def _ipc_producer(connection, bucket_size):
    """The trainer side, in its own process: share every bucket of Model(7)."""
    model = Model(7).cuda()
    sender = WeightSender(
        model,
        transport="cuda_ipc",
        bucket_size=bucket_size,
        version=5,
        device=torch.device("cuda"),
        publish=True,
    )
    connection.send(sender.total)
    for index in range(sender.total):
        connection.send(sender.export(index))
        assert connection.recv() == "copied"
    sender.release()
    expected = io.BytesIO()
    torch.save({n: p.detach().cpu() for n, p in model.named_parameters()}, expected)
    connection.send_bytes(expected.getvalue())
    connection.close()


@pytest.mark.gpu
@pytest.mark.parametrize("on_gpu", [False, True])
def test_cuda_ipc_crosses_processes_bit_for_bit(on_gpu):
    if not torch.cuda.is_available():
        pytest.skip("CUDA IPC needs a CUDA GPU.")
    context = mp.get_context("spawn")
    parent, child = context.Pipe()
    producer = context.Process(target=_ipc_producer, args=(child, 1))
    producer.start()
    try:
        # The rollout policy may sit on the CPU while it sleeps, or on the GPU.
        target = Model(0).cuda() if on_gpu else Model(0)
        receiver = WeightReceiver(target)
        total = parent.recv()
        assert total == 4
        for _ in range(total):
            bucket = parent.recv()
            receiver.apply(select_bucket([bucket], torch.device("cuda", 0)))
            parent.send("copied")
        assert receiver.finish() == 5
        expected = torch.load(io.BytesIO(parent.recv_bytes()))
    finally:
        producer.join(timeout=60)
    assert producer.exitcode == 0
    for name, value in expected.items():
        assert torch.equal(dict(target.named_parameters())[name].cpu(), value), name


def test_sync_options_follow_the_recipe_weight_syncer():
    from rehearsal.training.weight_sync import SyncOptions, sync_options

    # The recipes' default: configs/weight_syncer/cuda_ipc.yaml.
    assert sync_options(on_defaults({})) == SyncOptions("cuda_ipc", 1 << 30)
    ipc = {"weight_syncer": {"type": "cuda_ipc", "cuda_ipc": {"bucket_size": 64}}}
    assert sync_options(OmegaConf.create(ipc)) == SyncOptions("cuda_ipc", 64)
    tensors = {"weight_syncer": {"type": "tensors", "tensors": {"bucket_size": 32}}}
    assert sync_options(OmegaConf.create(tensors)) == SyncOptions("tensors", 32)
    typo = {"weight_syncer": {"type": "bucket", "bucket": {"bucket_size": 32}}}
    with pytest.raises(ValueError, match="cuda_ipc or tensors"):
        sync_options(OmegaConf.create(typo))
    ipc["weight_syncer"]["cuda_ipc"]["bucket_size"] = 0
    with pytest.raises(ValueError, match="must be positive"):
        sync_options(OmegaConf.create(ipc))
