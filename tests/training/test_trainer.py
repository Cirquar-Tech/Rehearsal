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

"""The trainer on CPU (gloo), sharded (FSDP2) and replicated: parity with a
one-process reference, resume, checkpoints across shardings."""

import os
import tempfile
import uuid
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from _fakes.algorithm import loss_config
from _fakes.recipe import algorithm_config
from _fakes.toy_policy import ACTION, CHUNK, DIM, ToyPolicy

from rehearsal.policies.openpi.backend import OpenPIBackend
from rehearsal.rollout.sample import ChunkStep, Sample
from rehearsal.training.actor import TrainActor, TrainerSpec
from rehearsal.training.advantages import compute_advantages
from rehearsal.training.batch import collate, rank_plans, sample_inputs
from rehearsal.training.fsdp import Fsdp2Engine, OptimConfig

pytestmark = pytest.mark.distributed

WORLD = 2
GROUPS = {"policy": ("actor", 1e-2), "critic": ("critic", 5e-2)}


def _spec(*, mixed: bool, sharding: str = "full_shard") -> TrainerSpec:
    return TrainerSpec(
        backend="_fakes.toy_policy:ToyBackend",
        embodiments=("robodojo",),
        model_cfg={"seed": 0, "mixed": mixed, "add_value_head": True},
        optim=OptimConfig(groups=GROUPS, clip_grad=1.0),
        loss=loss_config(critic=True),
        gradient_checkpointing=False,
        reshard_after_forward=True,
        sharding=sharding,
        seed=42,
        float32_matmul_precision="high",
    )


def _samples(seed: int, *, branches: int = 12) -> list[Sample]:
    generator = torch.Generator().manual_seed(seed)
    model = ToyPolicy(seed=0, mixed=False)
    samples = []
    for branch in range(branches):
        length = 1 + int(torch.randint(2, (), generator=generator))
        steps = []
        for chunk in range(length):
            inputs = {
                "x": torch.randn(DIM, generator=generator),
                "target": torch.randn(CHUNK, ACTION, generator=generator),
            }
            with torch.no_grad():
                out = model({key: value[None] for key, value in inputs.items()})
            noise = 0.05 * torch.randn((), generator=generator)
            steps.append(
                ChunkStep(
                    policy_inputs=inputs,
                    actions=torch.zeros(CHUNK, ACTION),
                    logprob=(out["logprobs"].sum() + noise).float(),
                    value=out["values"][0],
                    reward=float(torch.rand((), generator=generator)),
                    terminated=length == 1,
                    truncated=False,
                    policy_version=0,
                )
            )
        samples.append(
            Sample(f"b{branch}", (branch,), 0, 0, steps, "robodojo", torch.tensor(0.3))
        )
    return samples


def _rank_plans(seed: int, *, filtered=False):
    """Every rank's plan, with each rank's ``(positions, inputs)`` parts."""
    samples = _samples(seed)
    if filtered:
        samples[-1].steps[-1].reward_valid = False
    advantages = compute_advantages(samples, algorithm_config("gae"), critic=True)
    plans = rank_plans(
        collate(advantages, ("robodojo",)),
        branches_per_step=6,
        rows_per_step=8,
        update_epochs=2,
        world_size=WORLD,
        micro_batch_rows=3,
        reduction="chunk_mean",
        seed=seed,
    )
    parts = [
        [(list(range(len(plan.keys))), sample_inputs(samples, plan.keys))]
        for plan in plans
    ]
    return plans, parts


def _plans(seed: int, *, filtered=False):
    """Every rank's micro-batches, ``[rank][step][micro]``."""
    plans, parts = _rank_plans(seed, filtered=filtered)
    return [plan.micro_batches(part[0][1]) for plan, part in zip(plans, parts)]


def _join(rank: int, init_method: str) -> None:
    os.environ.update(
        RANK=str(rank),
        WORLD_SIZE=str(WORLD),
        LOCAL_RANK=str(rank),
        GLOO_SOCKET_IFNAME="lo",
    )
    dist.init_process_group(
        "gloo", init_method=init_method, rank=rank, world_size=WORLD
    )


def _init_method() -> str:
    return f"file://{tempfile.gettempdir()}/rehearsal_trainer_{uuid.uuid4().hex}"


def _train_worker(
    rank: int,
    init_method: str,
    out: str,
    mixed: bool,
    sharding: str = "full_shard",
    filtered: bool = False,
    custom: bool = False,
) -> None:
    _join(rank, init_method)
    spec = _spec(mixed=mixed, sharding=sharding)
    if custom:
        spec.loss = loss_config(
            critic=True, policy_loss_fn="_fakes.algorithm:clipped_loss"
        )
    actor = TrainActor(spec)
    info = actor.init()
    plans, parts = _rank_plans(1, filtered=filtered)
    metrics = actor.train(plans[rank], parts[rank])
    params = {
        name: t.detach().clone() for name, t in actor.engine.iter_full_parameters()
    }
    if rank == 0:
        torch.save({"params": params, "metrics": metrics, "info": info}, out)
    actor.shutdown()


def _resume_worker(
    rank: int,
    init_method: str,
    out: str,
    ckpt: str,
    saved_with: str = "full_shard",
    loaded_with: str = "full_shard",
) -> None:
    _join(rank, init_method)
    first = TrainActor(_spec(mixed=False, sharding=saved_with))
    first.init()
    first.update(_plans(1)[rank])
    first.save(ckpt)
    first.update(_plans(2)[rank])
    continued = first.parameter_checksum()
    second = TrainActor(_spec(mixed=False, sharding=loaded_with))
    second.init()
    second.load(ckpt)
    second.sleep()
    second.wake()
    second.update(_plans(2)[rank])
    resumed = second.parameter_checksum()
    if rank == 0:
        torch.save({"continued": continued, "resumed": resumed}, out)
    dist.destroy_process_group()


def _reference_params(*, filtered: bool) -> dict[str, torch.Tensor]:
    """The same update without sharding: one process, all rows of each step."""
    model = ToyPolicy(seed=0, mixed=False)
    groups = {"policy": [], "critic": []}
    for name, param in model.named_parameters():
        groups["critic" if "value_head" in name else "policy"].append(param)
    optimizers = {
        group: torch.optim.AdamW(params, lr=GROUPS[group][1], betas=(0.9, 0.95))
        for group, params in groups.items()
    }
    plans = _plans(1, filtered=filtered)
    objective = _spec(mixed=False).loss.build()
    for step in range(len(plans[0])):
        total = 0
        for rank in range(WORLD):
            for batch in plans[rank][step]:
                out = model(batch.policy_inputs, compute_values=True)
                rows = out["logprobs"].shape[0]
                from rehearsal.core.policy import RowOutputs

                outputs = RowOutputs(
                    logprobs=out["logprobs"].reshape(rows, -1).sum(-1),
                    values=out["values"],
                )
                loss, _ = objective.micro_batch_loss(outputs, batch)
                total = total + loss
        total.backward()
        for group, optimizer in optimizers.items():
            torch.nn.utils.clip_grad_norm_(groups[group], 1.0)
            optimizer.step()
            optimizer.zero_grad()
    return dict(model.named_parameters())


@pytest.mark.parametrize("sharding", ["full_shard", "no_shard"])
@pytest.mark.parametrize(
    "filtered,custom", [(False, False), (True, False), (True, True)]
)
def test_an_update_matches_a_one_process_reference(
    tmp_path, sharding, filtered, custom
):
    out = str(tmp_path / "result.pt")
    mp.spawn(
        _train_worker,
        args=(_init_method(), out, False, sharding, filtered, custom),
        nprocs=WORLD,
    )
    result = torch.load(out, weights_only=False)
    reference = _reference_params(filtered=filtered)
    for name, param in reference.items():
        torch.testing.assert_close(
            result["params"][name], param.detach(), rtol=1e-5, atol=1e-6
        )
    metrics = result["metrics"]
    if custom:
        assert metrics["train/custom/surrogate"] == metrics["train/policy_loss"]
        assert "train/clip_fraction" not in metrics
    assert metrics["train/steps"] == 4
    for role in ("actor", "critic"):
        assert metrics[f"train/{role}/optimizer_steps"] == 4
        assert metrics[f"train/{role}/grad_norm"] > 0
    # Before any update the policy is the rollout policy: |log ratio| ~ noise.
    assert 0 < metrics["train/rollout_ratio_abs"] < 0.2
    assert set(result["info"]) == {
        "rank",
        "sharding",
        "units",
        "trainable_parameters",
    }
    assert result["info"]["sharding"] == sharding
    assert (result["info"]["units"] == 0) is (sharding == "no_shard")


@pytest.fixture
def single_rank():
    dist.init_process_group("gloo", init_method=_init_method(), rank=0, world_size=1)
    try:
        yield
    finally:
        dist.destroy_process_group()


def _qwen_engine(*, freeze_backbone=False):
    model = torch.nn.Module()
    model.policy = torch.nn.Parameter(torch.zeros(2))
    model.critic = torch.nn.Module()
    model.critic.backbone = torch.nn.ParameterDict({"weight": torch.zeros(2)})
    model.critic.backbone.requires_grad_(not freeze_backbone)
    model.critic.value_head = torch.nn.Parameter(torch.zeros(2))
    engine = Fsdp2Engine(
        model,
        units=[],
        group_of=OpenPIBackend().optimizer_group,
        optim=OptimConfig(groups={**GROUPS, "critic_backbone": ("critic", 1e-3)}),
        device=torch.device("cpu"),
        sharding="no_shard",
    )
    expected = {"actor": {"policy": 1e-2}, "critic": {"critic": 5e-2}}
    if not freeze_backbone:
        expected["critic"]["critic_backbone"] = 1e-3
    assert {
        role: {g["name"]: g["lr"] for g in opt.param_groups}
        for role, opt in engine.optimizers.items()
    } == expected
    return engine


@pytest.mark.parametrize("sharding", ["no_shard", "full_shard"])
def test_separate_modules_resume_existing_qwen_optimizer_state(
    single_rank, tmp_path, sharding
):
    from rehearsal.policies.openpi.checkpoint import checkpoint_name

    def build(split):
        module = torch.nn.Module()
        if split:
            module.actor = torch.nn.Module()
            module.actor.policy = torch.nn.Linear(2, 2)
            module.critic = torch.nn.Linear(2, 1)
            module.checkpoint_name = lambda key: checkpoint_name(
                key, critic_prefix="qwen_critic."
            )
        else:
            module.policy = torch.nn.Linear(2, 2)
            module.qwen_critic = torch.nn.Linear(2, 1)
        return Fsdp2Engine(
            module,
            units=[],
            group_of=OpenPIBackend().optimizer_group
            if split
            else lambda key: "critic" if key.startswith("qwen_critic.") else "policy",
            optim=OptimConfig(groups=GROUPS, clip_grad=1.0),
            device=torch.device("cpu"),
            sharding=sharding,
        )

    def update(engine, sign):
        # Reverse the gradient on resume so missing Adam moments change the update.
        for i, p in enumerate(engine.module.parameters()):
            p.grad = torch.ones_like(p) * (sign * (i + 1))
        engine.step()

    source = build(False)
    update(source, 1)
    source.save(tmp_path)
    target = build(True)
    target.load(tmp_path)
    update(source, -1)
    update(target, -1)
    source.save_full_weights(tmp_path / "before.pt")
    target.save_full_weights(tmp_path / "after.pt")
    original = torch.load(tmp_path / "before.pt", weights_only=True)
    restored = torch.load(tmp_path / "after.pt", weights_only=True)
    torch.testing.assert_close(original, restored, rtol=0, atol=0)
    target.save(tmp_path / "split")
    source.load(tmp_path / "split")


def test_actor_and_critic_have_independent_clipping(single_rank):
    def train(actor_scale, critic_scale):
        engine = _qwen_engine()
        model = engine.module
        # Prime the moments so scaling only the next gradient affects Adam's update.
        for p in model.parameters():
            p.grad = torch.tensor([0.1, 0.2])
        engine.step()
        model.policy.grad = torch.tensor([0.4, -0.3]) * actor_scale
        model.critic.backbone.weight.grad = torch.tensor([0.3, 0.0]) * critic_scale
        model.critic.value_head.grad = torch.tensor([0.0, 0.4]) * critic_scale
        metrics = engine.step()
        assert metrics["train/actor/grad_norm"] == pytest.approx(0.5 * actor_scale)
        assert metrics["train/critic/grad_norm"] == pytest.approx(0.5 * critic_scale)
        return model.state_dict()

    baseline = train(1, 1)
    large_actor = train(1000, 1)
    large_critic = train(1, 1000)
    for name, value in baseline.items():
        assert torch.equal(large_actor[name], value) == (name != "policy")
        assert torch.equal(large_critic[name], value) == (name == "policy")


def _assert_same_training_state(actual, expected):
    torch.testing.assert_close(
        actual.module.state_dict(), expected.module.state_dict(), rtol=0, atol=0
    )
    for role, optimizer in actual.optimizers.items():
        reference = expected.optimizers[role].state_dict()
        result = optimizer.state_dict()
        assert result["param_groups"] == reference["param_groups"]
        torch.testing.assert_close(result["state"], reference["state"], rtol=0, atol=0)


@pytest.mark.parametrize("active", ["actor", "critic", None])
def test_checkpoint_does_not_start_an_idle_optimizer(single_rank, tmp_path, active):
    direct, saved = _qwen_engine(), _qwen_engine()
    for engine in (direct, saved):
        if active == "actor":
            # A real zero gradient still starts the optimizer.
            engine.module.policy.grad = torch.zeros(2)
        elif active == "critic":
            # One parameter group of this optimizer is still unused.
            engine.module.critic.value_head.grad = torch.ones(2)
        metrics = engine.step()
        for role, optimizer in engine.optimizers.items():
            assert engine.optimizer_steps[role] == int(role == active)
            assert metrics[f"train/{role}/skipped_step"] == float(role != active)
            assert len(optimizer.state) == int(role == active)
        assert metrics["train/actor/grad_norm"] == 0
        assert metrics["train/lr/critic_backbone"] == 1e-3

    saved.save(tmp_path)
    _assert_same_training_state(saved, direct)
    fresh, warm = _qwen_engine(), _qwen_engine()
    # The warm target has seen the backbone but not the head.
    warm.module.policy.grad = torch.ones(2)
    warm.module.critic.backbone.weight.grad = torch.ones(2)
    warm.step()
    for resumed in (fresh, warm):
        for opt in resumed.optimizers.values():
            for group in opt.param_groups:
                group["lr"] = 0.0
        resumed.load(tmp_path)
        _assert_same_training_state(resumed, direct)

    for engine in (direct, saved, fresh, warm):
        for p in engine.module.parameters():
            p.grad = torch.tensor([0.2, -0.1])
        engine.step()
    for engine in (saved, fresh, warm):
        _assert_same_training_state(engine, direct)


def test_checkpoint_failure_removes_idle_placeholders(
    single_rank, tmp_path, monkeypatch
):
    cold, warm = _qwen_engine(), _qwen_engine()
    cold.save(tmp_path)
    warm.module.policy.grad = torch.ones(2)
    warm.step()
    states = {role: opt.state for role, opt in warm.optimizers.items()}

    def fail(*args):
        raise RuntimeError("interrupted")

    monkeypatch.setattr("rehearsal.training.fsdp.get_state_dict", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        cold.save(tmp_path)
    assert all(not opt.state for opt in cold.optimizers.values())
    with pytest.raises(RuntimeError, match="interrupted"):
        warm.load(tmp_path)
    for role, opt in warm.optimizers.items():
        assert opt.state is states[role]


@pytest.mark.parametrize("freeze_backbone", [False, True])
def test_qwen_resume_restores_each_optimizer_group(
    single_rank, tmp_path, freeze_backbone
):
    def update(engine, scale):
        for i, param in enumerate(engine.module.parameters(), start=1):
            if param.requires_grad:
                param.grad = torch.tensor([0.1 * i, scale])
        engine.step()

    first = _qwen_engine(freeze_backbone=freeze_backbone)
    update(first, 0.2)
    first.save(tmp_path)
    resumed = _qwen_engine(freeze_backbone=freeze_backbone)
    for optimizer in resumed.optimizers.values():
        for group in optimizer.param_groups:
            group["lr"] = 0.0  # Only loading the checkpoint can restore the rates.
    resumed.load(tmp_path)
    _assert_same_training_state(resumed, first)

    update(first, -0.3)
    update(resumed, -0.3)
    _assert_same_training_state(resumed, first)


def test_mixed_dtype_blocks_are_sharded_per_dtype_and_train(tmp_path):
    out = str(tmp_path / "result.pt")
    mp.spawn(_train_worker, args=(_init_method(), out, True), nprocs=WORLD)
    result = torch.load(out, weights_only=False)
    # Two blocks, their two fp32 norms split off, and the root.
    assert result["info"]["units"] == 5
    initial = ToyPolicy(seed=0, mixed=True)
    for name, param in initial.named_parameters():
        trained = result["params"][name]
        assert trained.dtype == param.dtype
        # The unused head never has a gradient, so it never moves.
        changed = not torch.equal(trained, param.detach())
        assert changed != name.startswith("unused_head."), name


@pytest.mark.parametrize(
    "saved_with, loaded_with",
    [
        ("full_shard", "full_shard"),
        ("no_shard", "no_shard"),
        ("full_shard", "no_shard"),
        ("no_shard", "full_shard"),
    ],
)
def test_resume_from_a_checkpoint_continues_identically(
    tmp_path, saved_with, loaded_with
):
    out = str(tmp_path / "result.pt")
    ckpt = str(tmp_path / "ckpt")
    mp.spawn(
        _resume_worker,
        args=(_init_method(), out, ckpt, saved_with, loaded_with),
        nprocs=WORLD,
    )
    result = torch.load(out, weights_only=False)
    if saved_with == loaded_with:
        assert result["resumed"] == result["continued"]
    else:
        # The shardings reduce gradients in another order: float rounding only.
        torch.testing.assert_close(
            result["resumed"], result["continued"], rtol=1e-6, atol=0.0
        )
    assert Path(ckpt, "dcp_checkpoint").is_dir()


def _unused_worker(rank: int, init_method: str, out: str) -> None:
    from rehearsal.training.fsdp import _average_gradients

    _join(rank, init_method)
    used = torch.nn.Parameter(torch.zeros(3))
    sometimes = torch.nn.Parameter(torch.zeros(2))
    never = torch.nn.Parameter(torch.zeros(1))
    used.grad = torch.full((3,), float(rank + 1))
    if rank == 0:
        sometimes.grad = torch.full((2,), 4.0)
    _average_gradients([used, sometimes, never], WORLD)
    if rank == 1:
        torch.save(
            {"used": used.grad, "sometimes": sometimes.grad, "never": never.grad}, out
        )
    dist.destroy_process_group()


def test_gradients_average_across_ranks_including_unused_parameters(tmp_path):
    out = str(tmp_path / "grads.pt")
    mp.spawn(_unused_worker, args=(_init_method(), out), nprocs=WORLD)
    grads = torch.load(out, weights_only=False)
    torch.testing.assert_close(grads["used"], torch.full((3,), 1.5))
    # Unused on this rank: counted as zero, so the average halves rank 0's.
    torch.testing.assert_close(grads["sometimes"], torch.full((2,), 2.0))
    assert grads["never"] is None


def test_mixed_dtype_models_train_unsharded(tmp_path):
    out = str(tmp_path / "result.pt")
    mp.spawn(_train_worker, args=(_init_method(), out, True, "no_shard"), nprocs=WORLD)
    result = torch.load(out, weights_only=False)
    initial = ToyPolicy(seed=0, mixed=True)
    for name, param in initial.named_parameters():
        trained = result["params"][name]
        assert trained.dtype == param.dtype
        # The unused head never has a gradient, so it never moves.
        changed = not torch.equal(trained, param.detach())
        assert changed != name.startswith("unused_head."), name


def _pinned_worker(rank: int, init_method: str, out: str) -> None:
    os.environ.update(RANK="0", WORLD_SIZE="1", LOCAL_RANK="0")
    dist.init_process_group("nccl", init_method=init_method, rank=0, world_size=1)
    plans = _plans(1)[0]
    slept = TrainActor(_spec(mixed=True, sharding="no_shard"))
    slept.init()
    steady = TrainActor(_spec(mixed=True, sharding="no_shard"))
    steady.init()
    record = {}
    for round_ in range(2):
        slept.update(plans)
        steady.update(plans)
        slept.sleep()
        params = list(slept.engine.module.parameters())
        state = [
            v
            for optimizer in slept.engine.optimizers.values()
            for s in optimizer.state.values()
            for v in s.values()
            if v.ndim > 0
        ]
        record[f"offloaded_{round_}"] = all(
            t.device.type == "cpu" and t.is_pinned() for t in params + state
        )
        slept.wake()
        record[f"onloaded_{round_}"] = all(p.is_cuda for p in params)
    record["same"] = slept.parameter_checksum() == steady.parameter_checksum()
    torch.save(record, out)
    dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_unsharded_state_sleeps_in_pinned_memory_and_trains_on(tmp_path):
    out = str(tmp_path / "pinned.pt")
    mp.spawn(_pinned_worker, args=(_init_method(), out), nprocs=1)
    record = torch.load(out, weights_only=False)
    assert record == {
        "offloaded_0": True,
        "onloaded_0": True,
        "offloaded_1": True,
        "onloaded_1": True,
        "same": True,
    }


def test_backend_can_add_a_parameter_group_to_the_actor(single_rank):
    model = torch.nn.Module()
    model.policy = torch.nn.Parameter(torch.zeros(1))
    model.adapter = torch.nn.Parameter(torch.zeros(1))
    engine = Fsdp2Engine(
        model,
        units=[],
        group_of=lambda name: name,
        optim=OptimConfig(
            groups={"policy": ("actor", 0.01), "adapter": ("actor", 0.02)}
        ),
        device=torch.device("cpu"),
        sharding="no_shard",
    )
    (model.policy + model.adapter).sum().backward()
    metrics = engine.step()
    assert set(engine.optimizers) == {"actor"}
    assert metrics["train/lr/adapter"] == 0.02
    assert model.policy.item() == pytest.approx(-0.01)
    assert model.adapter.item() == pytest.approx(-0.02)
    assert model.adapter.grad is None


def test_units_tied_to_outside_parameters_stay_with_the_root(tmp_path):
    from rehearsal.training.fsdp import shard_units

    os.environ.update(RANK="0", WORLD_SIZE="1", LOCAL_RANK="0", GLOO_SOCKET_IFNAME="lo")
    dist.init_process_group("gloo", init_method=_init_method(), rank=0, world_size=1)
    try:
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import FSDPModule

        class Tied(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed = torch.nn.Embedding(5, 4)
                inner = torch.nn.Linear(4, 4)
                self.outer = torch.nn.Sequential(inner, torch.nn.Linear(4, 4))
                self.head = torch.nn.Linear(4, 5)
                self.head.weight = self.embed.weight

            def forward(self, tokens):
                return self.head(self.outer(self.embed(tokens)))

        model = Tied()
        mesh = init_device_mesh("cpu", (1,))
        # The outer unit is checked after its inner unit was sharded.
        units = [model.outer[0], model.outer, model.head]
        assert shard_units(model, units, mesh=mesh) == 3
        assert isinstance(model.outer, FSDPModule)
        assert not isinstance(model.head, FSDPModule)
        assert isinstance(model, FSDPModule)
    finally:
        dist.destroy_process_group()
