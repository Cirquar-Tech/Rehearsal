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

"""Run PPO with a Critic plugin and tiny CPU models, including replay and resume."""

import asyncio
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from _fakes.rollout import A, FakeSource, FakeWorldModel, P
from torch import nn

from rehearsal.core.critic import BaseCritic, CriticBackend
from rehearsal.examples import compose_example
from rehearsal.policies.openpi import with_critic
from rehearsal.policies.openpi.backend import OpenPIBackend
from rehearsal.rollout import storage
from rehearsal.rollout.contexts import GroupPlan, MultiEmbodimentContextSource
from rehearsal.rollout.imagined import (
    EmbodimentOptions,
    EmbodimentRollout,
    RolloutEnv,
    imagined_rollout,
)
from rehearsal.rollout.planner import group_outcome
from rehearsal.services import LocalPolicyService, LocalWorldModelService
from rehearsal.training.actor import trainer_spec
from rehearsal.training.advantages import compute_advantages
from rehearsal.training.batch import collate, rank_plans, sample_inputs
from rehearsal.training.fsdp import Fsdp2Engine
from rehearsal.utils.seeding import isolated_seed


def _config(estimator="gae", scale=0.25):
    return compose_example(
        "robodojo/toy",
        [
            "algorithm=ppo" if estimator == "gae" else "algorithm=sequence_advantage",
            "algorithm.gamma=1.0",
            "algorithm.gae_lambda=1.0",
            "algorithm.normalize_advantages=false",
            "critic=custom",
            "actor.model.critic.type=_fakes.critic:StateCriticBackend",
            f"+actor.model.critic.scale={scale}",
        ],
    )


def test_external_backend_validates_its_own_options():
    with pytest.raises(ValueError, match="critic.scale must be positive"):
        OpenPIBackend().validate_critic(_config(scale=0.0))


class _Actor(nn.Module):
    """Zero actions make the fake world's two transitions deterministic."""

    config = SimpleNamespace(train_expert_only=False)

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))
        self.samples = 0

    def prepare_observation(self, obs):
        return SimpleNamespace(batch={"state": obs["states"] + 1})

    def sample_actions(self, prepared, mode, *, sampling_seeds=None):
        self.samples += 1
        inputs = prepared.batch
        return torch.zeros(len(inputs["state"]), P, A), {
            "prev_logprobs": self(inputs)["logprobs"],
            "forward_inputs": inputs,
        }

    def forward(self, forward_inputs):
        return {"logprobs": forward_inputs["state"].mean(-1) * self.weight}


class _LinearCritic(BaseCritic):
    def __init__(self, dtype):
        super().__init__()
        self.head = nn.Linear(2, 1, dtype=dtype)

    def prepare_inputs(self, observations, normalized_state):
        return {"state": observations["states"]}

    def forward(self, inputs):
        return {"values": self.head(inputs["state"]).squeeze(-1)}


class _LinearBackend(CriticBackend):
    def __init__(self):
        # Simulate a plugin that draws random numbers on first resolution.
        torch.rand(5)

    def build(self, model_cfg, dtype):
        return _LinearCritic(dtype)


def test_fresh_and_cached_plugin_initialization_leave_worker_rng_untouched():
    cfg = _config()
    cfg.actor.seed = 73
    cfg.actor.model.critic.type = f"{__name__}:_LinearBackend"
    obs = {"states": torch.ones(2, 2)}

    def replica(worker_seed):
        with isolated_seed(worker_seed):
            before = torch.get_rng_state()
            model = with_critic(_Actor(), cfg.actor.model).eval()
            values = model.predict_value_batch(obs)
            assert torch.equal(before, torch.get_rng_state())
        return model.critic, values

    first, a = replica(11)
    second, b = replica(27)
    with isolated_seed(73):
        expected = nn.Linear(2, 1)
    for critic in (first, second):
        torch.testing.assert_close(
            critic.head.state_dict(), expected.state_dict(), atol=0, rtol=0
        )
    assert torch.equal(a, b)
    cfg.actor.model.critic.init_seed = 74
    other, _ = replica(11)
    assert not torch.equal(first.head.weight, other.head.weight)


def _replay(model, root, bootstrap):
    source = MultiEmbodimentContextSource({"robodojo": FakeSource(anchors=1)})
    plan = GroupPlan(group_id=(0, 0), anchor=source.anchors()[0], seeds=(7,))
    policy = LocalPolicyService(model, max_batch=1, max_delay_s=0)
    wm = LocalWorldModelService(FakeWorldModel(scores=True), max_batch=1, max_delay_s=0)
    env = RolloutEnv(
        source,
        policy,
        wm,
        reward=None,
        embodiments={"robodojo": EmbodimentRollout(EmbodimentOptions(2, 0, None, 10))},
        bootstrap=bootstrap,
    )
    try:
        (samples,) = asyncio.run(imagined_rollout(env, [plan]))
    finally:
        env.close()
        wm.close()
        policy.close()
        source.close()

    target = storage.step_path(root, 0)
    staging = storage.stage_step(target)
    storage.save_samples(storage.rank_directory(staging, 0), samples)
    storage.commit_step(staging, target, 0, [[plan]], [group_outcome(plan, samples)])
    loaded, _ = storage.load_replay_step(root, 0)
    return loaded


@pytest.fixture
def single_rank(tmp_path):
    dist.init_process_group(
        "gloo", init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1
    )
    try:
        yield
    finally:
        dist.destroy_process_group()


@pytest.mark.distributed
@pytest.mark.parametrize("estimator", ["gae", "sequence_advantage"])
@pytest.mark.parametrize("sharding", ["no_shard", "full_shard"])
def test_external_critic_rollout_replay_and_resume(
    single_rank, tmp_path, estimator, sharding
):
    cfg = _config(estimator)
    backend = OpenPIBackend()
    backend.validate_critic(cfg)
    spec = trainer_spec(cfg)
    algorithm = cfg.algorithm
    rollout = with_critic(_Actor(), spec.model_cfg).eval()
    samples = _replay(rollout, tmp_path, algorithm.bootstrap)
    (sample,) = samples

    # The actor and critic each use a field called state. The actor stores
    # its full vector, and the plugin receives its own scalar on replay.
    assert sample.length == rollout.actor.samples == 2
    assert [float(s.value) for s in sample.steps] == [0.25, 0.3125]
    assert sample.steps[0].policy_inputs["critic_state"].ndim == 0
    assert sample.steps[0].policy_inputs["state"].ndim == 1
    advantages = compute_advantages(
        samples, spec.loss.algorithm, critic=spec.loss.critic
    )
    if estimator == "gae":
        assert float(sample.bootstrap_value) == 0.4375
        assert advantages.returns.tolist() == [[1.4375, 1.1875]]
    else:
        assert sample.bootstrap_value is None
        assert advantages.returns.tolist() == [[1.0, 0.0]]
        assert advantages.value_valid.tolist() == [[True, False]]

    (plan,) = rank_plans(
        collate(advantages, spec.embodiments),
        branches_per_step=1,
        update_epochs=1,
        world_size=1,
        micro_batch_rows=2,
        reduction=algorithm.reduction,
        seed=0,
    )
    ((batch,),) = plan.micro_batches(sample_inputs(samples, plan.keys))
    objective = spec.loss.build()

    def engine():
        model = with_critic(_Actor(), spec.model_cfg)
        return Fsdp2Engine(
            model,
            units=backend.shard_units(model),
            group_of=backend.optimizer_group,
            optim=spec.optim,
            device=torch.device("cpu"),
            sharding=sharding,
        )

    def update(trainer):
        loss, _ = objective.loss(trainer.module, backend, batch)
        loss.backward()
        metrics = trainer.step()
        for role in ("actor", "critic"):
            assert metrics[f"train/{role}/grad_norm"] > 0
            assert metrics[f"train/{role}/skipped_step"] == 0

    first = engine()
    update(first)
    first.save(tmp_path)
    export = tmp_path / "actor/model_state_dict/full_weights.pt"
    first.save_full_weights(export)
    assert set(torch.load(export, weights_only=True)) == {"weight", "critic.scale"}
    actor = _Actor()
    backend.load_trained_weights(actor, tmp_path)
    backend.load_trained_weights(rollout, tmp_path)
    assert actor.weight.item() == rollout.actor.weight.item() != 0
    assert rollout.critic.scale.item() != 0.25

    resumed = engine()
    resumed.load(tmp_path)
    # Reverse both gradients so dropping Adam moments on load changes the result.
    batch.advantages.neg_()
    batch.returns.neg_()
    update(first)
    update(resumed)
    torch.testing.assert_close(
        dict(first.iter_full_parameters()),
        dict(resumed.iter_full_parameters()),
        atol=0,
        rtol=0,
    )
