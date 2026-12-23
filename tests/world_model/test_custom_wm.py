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

"""Exercise an external joint14 world model on CPU, through the local WM HTTP service."""

import asyncio
from types import SimpleNamespace

import torch
from _fakes.recipe import named_run

from rehearsal.core.specs import WorldModelSpec
from rehearsal.core.world_model import (
    BaseWorldModel,
    WorldModelBackend,
    WorldModelRolloutRequest,
)
from rehearsal.core.world_model_io import (
    WorldModelContext,
    WorldModelEnvOutput,
    advance_contexts,
)
from rehearsal.embodiment_config import resolve_config
from rehearsal.embodiments import get_embodiment


class JointTracker(BaseWorldModel):
    def __init__(self, gain, context_length):
        super().__init__()
        self.gain = gain
        self.context_length = context_length

    def rollout(self, request: WorldModelRolloutRequest) -> WorldModelEnvOutput:
        # Recorded frames can have a singleton batch axis. Generated frames
        # in the next context have that axis removed by advance_contexts.
        last = [ctx.condition_observations[-1] for ctx in request.contexts]
        state = torch.stack([obs["states"].reshape(14) for obs in last])
        images = {
            name: torch.stack(
                [obs["images"][name].reshape(*frame.shape[-3:]) for obs in last]
            )
            for name, frame in last[0]["images"].items()
        }
        tasks = [ctx.task_description for ctx in request.contexts]
        observations = []
        for command in request.actions.to(state).unbind(dim=1):
            state = torch.lerp(state, command, self.gain)
            observations.append(
                {"states": state, "images": images, "task_descriptions": tasks}
            )
        return WorldModelEnvOutput(
            observations=observations,
            next_contexts=advance_contexts(
                request.contexts,
                request.policy_actions,
                observations,
                self.context_length,
            ),
        )


class JointBackend(WorldModelBackend):
    name = "joint_tracker"

    def validate_offline_cfg(self, cfg, embodiment):
        if embodiment.name != "realworld":
            raise ValueError("JointTracker needs the Aloha realworld embodiment.")
        if not 0 < cfg.world_model_env.model.gain <= 1:
            raise ValueError("gain must be in (0, 1].")
        if not 1 <= cfg.world_model.condition_length <= cfg.world_model.target_length:
            raise ValueError("A generated chunk must cover the next context.")

    def spec(self, cfg):
        return WorldModelSpec(
            condition_length=cfg.world_model.condition_length,
            chunk_length=cfg.world_model.target_length,
            action_space="joint14",
            cameras=tuple(get_embodiment(cfg.env.train.env_type).cameras),
            predicts_states=True,
        )

    def runtime_cfg(self, cfg, model_cfg):
        return SimpleNamespace(
            precision=model_cfg.precision,
            gain=model_cfg.gain,
            context_length=cfg.world_model.condition_length,
        )

    def build(self, model_cfg, torch_dtype=None):
        return JointTracker(model_cfg.gain, model_cfg.context_length)


def tracker_config():
    from _fakes.recipe import compose_case

    return compose_case(
        "aloha",
        overrides=[
            "wm=custom",
            f"world_model_env.model.model_type={__name__}:JointBackend",
            "world_model_env.model.precision=fp32",
            "+world_model_env.model.gain=0.25",
            "rollout.services.world_model.max_concurrency=1",
        ],
    )


async def smoke_test():
    from rehearsal.rollout.world_model_worker import WorldModelWorker
    from rehearsal.services.world_model import WorldModelClient
    from rehearsal.world_models import world_model_backend

    cfg = tracker_config()
    backend = world_model_backend(cfg)
    backend.validate_offline_cfg(cfg, get_embodiment(cfg.env.train.env_type))
    spec = backend.spec(cfg)
    contexts = [
        WorldModelContext(
            condition_observations=[
                {
                    "states": torch.zeros(1, 14),
                    "images": {
                        cam: torch.full((1, 8, 8, 3), i, dtype=torch.uint8)
                        for cam in spec.cameras
                    },
                    "task_descriptions": [f"branch {i}"],
                }
                for _ in range(spec.condition_length)
            ],
            condition_actions=[
                torch.zeros(14) for _ in range(spec.condition_length - 1)
            ],
            task_description=f"branch {i}",
            metadata={"embodiment": "realworld"},
        )
        for i in range(2)
    ]
    worker = WorldModelWorker(resolve_config(named_run(cfg)), rank=0)
    expected = [0.0, 0.0]
    try:
        from rehearsal.services.world_model import WorldModelTransport

        client = WorldModelClient(
            [worker.init()],
            options=WorldModelTransport.from_config(cfg.rollout.services.world_model),
        )
        for turn in (1, 2):
            worker.wake()
            targets = [float(turn), -float(turn)]
            steps = await asyncio.gather(
                *(
                    client.step(ctx, torch.full((spec.chunk_length, 14), target))
                    for ctx, target in zip(contexts, targets, strict=True)
                )
            )
            worker.sleep()
            contexts = [step.next_context for step in steps]
            for i, step in enumerate(steps):
                assert len(step.observations) == spec.chunk_length
                for obs in step.observations:
                    expected[i] += cfg.world_model_env.model.gain * (
                        targets[i] - expected[i]
                    )
                    torch.testing.assert_close(
                        obs["states"], torch.full((1, 14), expected[i])
                    )
                    assert obs["task_descriptions"] == [f"branch {i}"]
                    for cam in spec.cameras:
                        assert (obs["images"][cam] == i).all()
                assert len(contexts[i].condition_observations) == spec.condition_length
                assert contexts[i].metadata["step_count"] == turn * spec.chunk_length
    finally:
        if "client" in locals():
            await client.close()
        worker.shutdown()


def test_custom_wm_tracks_independent_branches_across_chunks():
    asyncio.run(smoke_test())
