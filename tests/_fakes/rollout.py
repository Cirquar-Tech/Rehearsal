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

"""Fake policy, world model, reward model and context source for rollout tests.

Every output is a function of the branch's own inputs, so batching cannot
change a branch, and branches end in every possible way: with THRESHOLD and
three chunks, anchor states 0.0, 1.0, 2.0 and 0.5 give a branch that runs out
of chunks, two that terminate (after two chunks and after one) and one that
its recorded horizon truncates (anchor 3).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from rehearsal.core.observation import EMBODIMENTS
from rehearsal.core.reward import FULL_MARKS, BaseRewardModel, WorldRewardOutput
from rehearsal.core.world_model import BaseWorldModel
from rehearsal.core.world_model_io import (
    ROLLOUT_CHUNK_INDEX,
    WorldModelContext,
    WorldModelEnvOutput,
    advance_contexts,
)
from rehearsal.data.anchors import AnchorRef
from rehearsal.rollout.contexts import ContextSource
from rehearsal.rollout.models import RolloutModels

P, A, D = 4, 2, 3
THRESHOLD = 3.0
STATES = (0.0, 1.0, 2.0, 0.5)
HORIZON_ANCHOR = 3


def frame(states: torch.Tensor, task: str = "stack") -> dict:
    rows = int(states.shape[0])
    pixels = (states.mean(-1) * 10).clamp(0, 255).to(torch.uint8)
    return {
        "states": states,
        "images": {"head": pixels.reshape(rows, 1, 1, 1).expand(rows, 2, 2, 3)},
        "task_descriptions": [task] * rows,
    }


def context(anchor: int) -> WorldModelContext:
    """The context of anchor ``anchor`` (its state cycles through STATES)."""
    observation = frame(torch.full((1, D), STATES[anchor % len(STATES)]))
    # Recorded fields no policy may read.
    observation["reference_pose"] = torch.full((1, 2), float(anchor))
    metadata = {"anchor_id": anchor, "task": "stack", "step_count": 0}
    if anchor % len(STATES) == HORIZON_ANCHOR:
        metadata["episode_horizon"] = {
            "mode": "recorded_episode_length_complete_rollout_v1",
            "max_episode_steps": 2 * P,
        }
        metadata["episode_elapsed_steps"] = 0
    return WorldModelContext(
        condition_observations=[observation],
        task_description="stack",
        metadata=metadata,
    )


class FakePolicy(torch.nn.Module):
    """Actions, logprobs and values are functions of each row's states."""

    def __init__(self) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.calls = 0

    def predict_value_batch(self, env_obs):
        return env_obs["states"].float().sum(-1)

    def predict_action_batch(self, env_obs, mode="train", compute_values=True):
        assert set(env_obs) <= {
            "images",
            "states",
            "task_descriptions",
            "extras",
            EMBODIMENTS,
        }
        self.calls += 1
        states = env_obs["states"].float()
        rows = int(states.shape[0])
        assert len(env_obs["task_descriptions"]) == rows
        actions = states.mean(-1)[:, None, None] + 0.01 * torch.arange(
            P * A, dtype=torch.float32
        ).reshape(1, P, A)
        result = {
            "prev_logprobs": -(actions**2),
            "prev_values": states.sum(-1, keepdim=True),
            "forward_inputs": {"states": states.clone()},
        }
        return actions, result


class FakeWorldModel(BaseWorldModel):
    """States move with the actions and the branch's chunk index."""

    def __init__(
        self, *, scores: bool = False, terminate_above: float | None = None
    ) -> None:
        super().__init__()
        self.scores = scores
        # Without rewards: terminate a chunk whose final state passes this.
        self.terminate_above = terminate_above
        self.seen = []
        self.residency = []

    def offload(self):
        self.residency.append("offload")
        return {"module_offloaded": 1.0}

    def reload(self):
        self.residency.append("reload")
        return {"module_reloaded": 1.0}

    def rollout(self, request):
        finals = []
        for index, item in enumerate(request.contexts):
            chunk = int(item.metadata.get(ROLLOUT_CHUNK_INDEX, 0))
            self.seen.append(
                (item.metadata["anchor_id"], chunk, item.metadata["step_count"])
            )
            state = item.condition_observations[-1]["states"].reshape(-1).float()
            action = request.policy_actions[index].float().mean()
            finals.append(state + 0.5 * action + 0.25 * (chunk + 1))
        final = torch.stack(finals)
        frames = [frame(final - 0.1), frame(final)]
        for generated in frames:
            generated["model_step"] = torch.zeros(len(finals))
        output = WorldModelEnvOutput(
            observations=frames,
            next_contexts=advance_contexts(
                request.contexts, request.policy_actions, frames, 2
            ),
        )
        if self.scores:
            rows, width = len(finals), int(request.policy_actions.shape[1])
            output.rewards = torch.zeros(rows, width)
            output.rewards[:, -1] = final.mean(-1)
            output.terminations = torch.zeros(rows, width, dtype=torch.bool)
            output.terminations[:, -1] = final.mean(-1) > THRESHOLD
        elif self.terminate_above is not None:
            rows, width = len(finals), int(request.policy_actions.shape[1])
            output.terminations = torch.zeros(rows, width, dtype=torch.bool)
            output.terminations[:, -1] = final.mean(-1) > self.terminate_above
        return output


class AsleepWorldModel(FakeWorldModel):
    """Starts asleep, as Saros does with ``serving.release_memory``; wakes and
    sleeps only when asked, and cannot roll out asleep."""

    def __init__(self) -> None:
        super().__init__()
        self.asleep = True

    def offload(self):
        if self.asleep:
            return {"module_offloaded": 0.0}
        self.asleep = True
        return super().offload()

    def reload(self):
        if not self.asleep:
            return {"module_reloaded": 0.0}
        self.asleep = False
        return super().reload()

    def rollout(self, request):
        if self.asleep:
            raise RuntimeError("the server is asleep; call wake() first")
        return super().rollout(request)


class FakeRewardModel(BaseRewardModel):
    """Rewards progress; terminates past THRESHOLD."""

    def __init__(self) -> None:
        super().__init__()
        self.residency = []
        self.closed = False

    def offload(self):
        self.residency.append("offload")
        return {"module_offloaded": 1.0}

    def reload(self):
        self.residency.append("reload")
        return {"module_reloaded": 1.0}

    def close(self):
        self.closed = True

    def score(self, request):
        start = request.observations["states"].float().mean(-1)
        final = request.next_observations[-1]["states"].float().mean(-1)
        rows, width = int(final.shape[0]), int(request.actions.shape[1])
        rewards = torch.zeros(rows, width)
        rewards[:, -1] = final - start
        terminations = torch.zeros(rows, width, dtype=torch.bool)
        terminations[:, -1] = final > THRESHOLD
        return WorldRewardOutput(
            rewards=rewards, terminations=terminations, aux={"final": final.clone()}
        )


class FakeWindowRewardModel(FakeRewardModel):
    """Rubric-like: a window of two chunks travels in the branch's next
    context (``request_metadata``); a complete window scores its sum on the
    chunk's last action. Never terminates."""

    PENDING = "fake_window"

    def request_metadata(
        self, *, current_obs, actions, output, contexts, scoring_indices
    ):
        windows = []
        for index in scoring_indices:
            window = list(contexts[index].metadata.get(self.PENDING, ()))
            window.append(float(output.observations[-1]["states"][index].mean()))
            metadata = output.next_contexts[index].metadata
            metadata.pop(self.PENDING, None)
            if len(window) < 2:
                metadata[self.PENDING] = window
                window = None
            windows.append(window)
        return {"windows": windows}

    def score(self, request):
        windows = request.metadata["windows"]
        rows, width = len(windows), int(request.actions.shape[1])
        rewards = torch.zeros(rows, width)
        for index, window in enumerate(windows):
            if window is not None:
                rewards[index, -1] = sum(window)
        return WorldRewardOutput(
            rewards=rewards,
            terminations=torch.zeros(rows, width, dtype=torch.bool),
            aux={"window": list(windows)},
            pending=torch.tensor([window is None for window in windows]),
        )


class EventLog(list):
    """What the fakes did, in order, across a rollout's models."""


class LoggedRewardModel(FakeRewardModel):
    """Logs residency changes and scoring calls into ``log``."""

    def __init__(self, log: EventLog, *, fail: bool = False) -> None:
        super().__init__()
        self.log = log
        self.fail = fail

    def offload(self):
        self.log.append("reward.offload")
        return super().offload()

    def reload(self):
        self.log.append("reward.reload")
        return super().reload()

    def score(self, request):
        self.log.append("reward.score")
        if self.fail:
            raise RuntimeError("the reward server failed")
        return super().score(request)


class LoggedWorldModel(FakeWorldModel):
    def __init__(self, log: EventLog) -> None:
        super().__init__()
        self.log = log

    def offload(self):
        self.log.append("world_model.offload")
        return super().offload()

    def reload(self):
        self.log.append("world_model.reload")
        return super().reload()

    def rollout(self, request):
        self.log.append("world_model.rollout")
        return super().rollout(request)


#: The event log of models built by :func:`build_logged_models` (tests reset it).
EVENTS = EventLog()


class FakeGroupServer:
    """Records the lifecycle of a host-owned server."""

    def __init__(self, url: str, gpus: str) -> None:
        self.url = url
        self.gpus = gpus
        self.stopped = False

        self.events = []

    def wake(self):
        self.events.append("wake")

    def sleep(self):
        self.events.append("sleep")

    def close(self):
        self.stopped = True


class FakeSource(ContextSource):
    """``anchors`` anchors of one task; anchor ``i`` builds :func:`context`."""

    def __init__(self, cfg: Any = None, *, anchors: int = len(STATES)) -> None:
        del cfg
        self.refs = [
            AnchorRef(
                key=f"stack/{i}@0",
                task="stack",
                task_id=0,
                index=i,
                attrs={"success": i % 2 == 0},
            )
            for i in range(int(anchors))
        ]
        self.builds = []
        self.closed = False

    def anchors(self):
        return self.refs

    def identity(self):
        return {"count": len(self.refs)}

    def build(self, anchor):
        self.builds.append(anchor.key)
        return context(anchor.index)

    def close(self):
        self.closed = True


@dataclass(kw_only=True)
class FakeModels(RolloutModels):
    """Describe both halves of an injected test setup for the two actors."""

    world_model: BaseWorldModel
    convert: Any = None


def build_models(cfg, *, device, log_dir, name, reward_endpoint=None):
    """Rollout models of fakes, for :class:`~rehearsal.rollout.worker.RolloutWorker`."""
    del log_dir, name
    return FakeModels(
        policy=FakePolicy(),
        world_model=FakeWorldModel(),
        convert=None,
        reward=FakeRewardModel(),
        device=device,
    )


def build_asleep_models(cfg, *, device, log_dir, name, reward_endpoint=None):
    """Like :func:`build_models`, with a world model that starts asleep."""
    del cfg, log_dir, name
    return FakeModels(
        policy=FakePolicy(),
        world_model=AsleepWorldModel(),
        convert=None,
        reward=FakeRewardModel(),
        device=device,
    )


def build_toy_models(cfg, *, device, log_dir, name, noise=0.0, reward_endpoint=None):
    """Rollout models whose policy is the trainer tests' toy policy, built from
    another seed than the trainer's, so a weight sync is visible. With
    ``noise`` the policy samples around its target, so the members of a group
    differ (in calling order: a run repeats itself, a resumed one does not)."""
    from _fakes.toy_policy import ToyPolicy

    from rehearsal.embodiment_config import EmbodimentConfigs

    model = EmbodimentConfigs(cfg).first.actor.model
    seed = int(model.seed) + 100

    class ToyRolloutPolicy(ToyPolicy):
        def __init__(self) -> None:
            super().__init__(
                seed=seed,
                mixed=bool(model.mixed),
                add_value_head=model.add_value_head,
            )
            self.generator = torch.Generator().manual_seed(seed)

        def _features(self, env_obs):
            states = env_obs["states"].float()
            x = torch.cat([states, states.flip(-1)], dim=-1)
            hidden = x
            for block in self.blocks:
                hidden = block(hidden)
            return x, hidden

        def predict_value_batch(self, env_obs):
            _, hidden = self._features(env_obs)
            return self.value_head(hidden)[:, 0]

        def predict_action_batch(self, env_obs, mode="train", compute_values=True):
            """Actions around the policy's mean; the offset is a function of
            the row's own states, so batching cannot change a branch."""
            import torch

            with torch.no_grad():
                x, hidden = self._features(env_obs)
                mean = self.head(hidden).reshape(len(x), -1)
                target = (
                    mean + 0.3 * torch.sin(7.0 * x.sum(-1, keepdim=True))
                ).reshape(len(x), 2, 3)
                if noise:
                    target = target + noise * torch.randn(
                        target.shape, generator=self.generator
                    )
                inputs = {"x": x, "target": target}
                out = self(inputs)
            return target, {
                "prev_logprobs": out["logprobs"],
                "prev_values": out["values"],
                "forward_inputs": inputs,
            }

    del log_dir, name
    return FakeModels(
        policy=ToyRolloutPolicy(),
        world_model=FakeWorldModel(),
        convert=None,
        reward=FakeRewardModel(),
        device=device,
    )


class FullMarksRewardModel(FakeRewardModel):
    """:class:`FakeRewardModel` whose every verdict reaches full marks."""

    def score(self, request):
        output = super().score(request)
        output.aux[FULL_MARKS] = [True] * int(output.rewards.shape[0])
        return output


def build_full_marks_models(cfg, *, device, log_dir, name, reward_endpoint=None):
    """:func:`build_toy_models` scored by :class:`FullMarksRewardModel`."""
    models = build_toy_models(cfg, device=device, log_dir=log_dir, name=name)
    models.reward = FullMarksRewardModel()
    return models


def build_noisy_toy_models(cfg, *, device, log_dir, name, reward_endpoint=None):
    """:func:`build_toy_models` whose policy samples: groups carry a signal."""
    return build_toy_models(cfg, device=device, log_dir=log_dir, name=name, noise=0.5)


def _fake_models(device, *, world_model, reward):
    return FakeModels(
        policy=FakePolicy(),
        world_model=world_model,
        convert=None,
        reward=reward,
        reward_resident=False,
        device=device,
    )


class FakeInvalidWindowRewardModel(FakeWindowRewardModel):
    """The window reward, but some complete windows get an invalid verdict:
    those whose sum's sixth decimal digit is even, so scoring as it goes and
    after generation judge the same windows invalid."""

    def score(self, request):
        output = super().score(request)
        valid = torch.ones(len(request.metadata["windows"]), dtype=torch.bool)
        for index, window in enumerate(request.metadata["windows"]):
            if window is not None and int(abs(sum(window)) * 1e6) % 2 == 0:
                valid[index] = False
                output.rewards[index] = 0.0
        output.valid = valid
        return output


def build_invalid_window_models(cfg, *, device, log_dir, name, reward_endpoint=None):
    """Like :func:`build_window_models`; some windows' verdicts are invalid."""
    del cfg, log_dir, name
    return _fake_models(
        device, world_model=FakeWorldModel(), reward=FakeInvalidWindowRewardModel()
    )


def build_window_models(cfg, *, device, log_dir, name, reward_endpoint=None):
    """Like :func:`build_models`, with the rubric-like window reward."""
    del cfg, log_dir, name
    return _fake_models(
        device, world_model=FakeWorldModel(), reward=FakeWindowRewardModel()
    )


def build_terminating_models(cfg, *, device, log_dir, name, reward_endpoint=None):
    """Like :func:`build_models`; the world model terminates too, earlier
    than the reward model for some branches."""
    del cfg, log_dir, name
    return _fake_models(
        device,
        world_model=FakeWorldModel(terminate_above=2.4),
        reward=FakeRewardModel(),
    )


def build_scoring_world_models(cfg, *, device, log_dir, name, reward_endpoint=None):
    """A world model that scores its own chunks, without a reward model."""
    del cfg, log_dir, name
    return _fake_models(device, world_model=FakeWorldModel(scores=True), reward=None)


def build_logged_models(cfg, *, device, log_dir, name, reward_endpoint=None):
    """Models that log into :data:`EVENTS`."""
    del log_dir, name
    fail = bool(cfg.get("fake_reward_fails", False))
    return _fake_models(
        device,
        world_model=LoggedWorldModel(EVENTS),
        reward=LoggedRewardModel(EVENTS, fail=fail),
    )


#: The two phase plans the recipes use (``rollout.phases``).
PLANS = {
    "inline": [["policy", "world_model", "reward"]],
    "after_generation": [["policy", "world_model"], ["reward"]],
}


def rollout_cfg(tmp_path, *, srt=False, algorithm="grpo", **rollout):
    """A recipe of the fakes: 6 anchors, GRPO groups of 2, 8 branches a step."""
    from _fakes.recipe import named_run, on_defaults, rollout_reward, srt_reward

    cfg = on_defaults(
        {
            "env": {
                "train": {
                    "env_type": "realworld",
                    "max_imagined_chunks_per_episode": 3,
                    "max_episode_steps": 0,
                }
            },
            "algorithm": {"group_size": 2, "rollout_epoch": 1},
            "world_model_env": {"total_num_envs": 8, "model": {}},
            "reward_model": srt_reward() if srt else rollout_reward(),
            "world_model": {"seed": 3},
            "runner": {"logger": {"log_path": str(tmp_path / "logs")}},
            "rollout": {
                "context": {
                    "source": "_fakes.rollout:FakeSource",
                    "source_args": {"anchors": 6},
                },
                "services": {
                    "policy": {"max_batch": 4, "max_delay_ms": 1},
                    "world_model": {"max_batch": 4, "max_delay_ms": 1},
                },
                **rollout,
            },
        },
        algorithm=algorithm,
    )
    from rehearsal.embodiment_config import resolve_config

    return resolve_config(named_run(cfg))


def build_endpoint_models(cfg, *, device, log_dir, name, reward_endpoint=None):
    """Logged models of a reward server group's worker; the endpoint is kept
    on the models as ``endpoint``."""
    del cfg, log_dir, name
    models = _fake_models(
        device,
        world_model=LoggedWorldModel(EVENTS),
        reward=LoggedRewardModel(EVENTS),
    )
    models.endpoint = reward_endpoint
    return models
