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


"""CUDA probes for the three colocated actors. No checkpoint or reward server."""

import os
from dataclasses import replace

import torch

from rehearsal.ray.pool import fetch
from rehearsal.rollout.worker import RolloutWorker
from rehearsal.rollout.world_model_worker import WorldModelWorker
from rehearsal.training.actor import TrainActor
from rehearsal.training.weight_sync import device_uuid

from .rollout import AsleepWorldModel, FakeModels, FakeRewardModel
from .toy_policy import ACTION, CHUNK, ToyPolicy


class DeviceProbe:
    def identity(self):
        assert torch.cuda.device_count() == 1
        return os.getpid(), device_uuid(0)


class Trainer(DeviceProbe, TrainActor):
    def fetch_rows(self, parts):
        rows = fetch([ref for _, ref in parts])
        for batch in rows:
            for row in batch:
                assert row["x"].device.type == "cpu"
                assert row["target"].shape == (CHUNK, ACTION)
        return sum(map(len, rows))


class Policy(DeviceProbe, RolloutWorker):
    def offloaded(self):
        return not next(self.models.policy.parameters()).is_cuda


class World(DeviceProbe, WorldModelWorker):
    def residency(self):
        return self.model.residency, self.model.offset.is_cuda


class _Policy(ToyPolicy):
    @torch.no_grad()
    def predict_action_batch(self, env_obs, mode):
        assert self.head.weight.is_cuda
        states = env_obs["states"].cuda()
        inputs = {
            "x": torch.cat([states, states], dim=-1),
            "target": states[:, None, :].expand(-1, CHUNK, -1),
        }
        out = self(inputs)
        return inputs["target"], {
            "prev_logprobs": out["logprobs"],
            "prev_values": out["values"],
            "forward_inputs": inputs,
        }


class _World(AsleepWorldModel):
    def __init__(self):
        super().__init__()
        self.register_buffer("offset", torch.zeros(1))

    def reload(self):
        self.cuda()
        return super().reload()

    def offload(self):
        self.cpu()
        return super().offload()

    def rollout(self, request):
        assert request.policy_actions.is_cuda and self.offset.is_cuda
        actions = (request.policy_actions + self.offset).cpu()
        return super().rollout(replace(request, policy_actions=actions))


def build_models(cfg, *, device, log_dir, name, reward_endpoint=None):
    # An external endpoint prevents automatic server startup. Scoring stays
    # in the fake; the world-model actor only keeps the world model.
    policy = _Policy(
        seed=17, mixed=False, add_value_head=cfg.actor.model.add_value_head
    )
    if reward_endpoint is not None:
        assert reward_endpoint.urls
        policy.to(device)
    return FakeModels(
        policy=policy, world_model=_World(), reward=FakeRewardModel(), device=device
    )
