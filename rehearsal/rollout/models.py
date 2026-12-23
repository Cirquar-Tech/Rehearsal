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

"""Model factories and ownership of colocated or dedicated reward servers.

Each world-model worker owns its inference engine. A policy worker owns its
policy and reward client. A managed reward server can share these GPUs or
use a dedicated controller. Its host controls the process and its memory.
"""

from __future__ import annotations

import copy
import os
from collections.abc import Collection
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from rehearsal.core.policy import BasePolicy
from rehearsal.core.reward import BaseRewardModel
from rehearsal.core.world_model import BaseWorldModel
from rehearsal.embodiment_config import EmbodimentConfigs, policy_model_cfg
from rehearsal.services.reward_server import SRTLaunchSpec
from rehearsal.serving.sglang.launcher import EngineHandle, launch

#: Roles in a generation or scoring phase.
POLICY, WORLD_MODEL, REWARD = "policy", "world_model", "reward"
ALL_MODELS = frozenset({POLICY, WORLD_MODEL, REWARD})


@dataclass
class RolloutModels:
    """A policy, its reward client (if scoring externally), and their device."""

    policy: BasePolicy
    reward: BaseRewardModel | None
    device: torch.device
    _resident: bool = field(default=True, repr=False)
    reward_resident: bool = field(default=True, repr=False)

    def sleep(self, models: Collection[str] = ALL_MODELS) -> None:
        """Free the GPU of ``models`` (all: for training): the policy moves to
        the CPU and any local reward model releases its memory."""
        if REWARD in models and self.reward is not None and self.reward_resident:
            self.reward.offload()
            self.reward_resident = False
        if POLICY in models and self._resident:
            self.policy.to("cpu")
            self._resident = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def wake(self, models: Collection[str] = ALL_MODELS) -> None:
        """Bring back the local models for this phase."""
        if POLICY in models and not self._resident:
            self.policy.to(self.device)
            self._resident = True
        if REWARD in models and self.reward is not None and not self.reward_resident:
            self.reward.reload()
            self.reward_resident = True

    def wake_policy(self) -> None:
        """Bring back only the policy (simulator evaluation)."""
        if not self._resident:
            self.policy.to(self.device)
            self._resident = True

    def close(self) -> None:
        if self.reward is not None:
            self.reward.close()


def build_policy(robots: EmbodimentConfigs, device: torch.device) -> BasePolicy:
    from rehearsal.policies import get_policy_backend

    model_cfg = policy_model_cfg(robots, rollout=True)
    backend = get_policy_backend(str(model_cfg.model_type))
    policy = backend.build(model_cfg)
    policy = policy.to(device)
    policy.eval()
    return policy


def build_world_model(
    robots: EmbodimentConfigs, owned: ExitStack
) -> tuple[BaseWorldModel, EngineHandle | None]:
    """Build one WM replica and, only when requested, one host-owned engine.

    Register cleanup before each subsequent step. Closing a worker releases
    the model adapters before the engine they borrow.
    """
    from rehearsal.config import torch_dtype_from_precision
    from rehearsal.embodiments import embodiment_for_cfg
    from rehearsal.rollout.embodiment_models import EmbodimentWorldModels
    from rehearsal.world_models import world_model_backend

    backend = world_model_backend(robots.first)
    # Use the same action contract as offline validation, before any engine starts.
    converts = {
        name: embodiment_for_cfg(sub).action_converter(
            backend.spec(sub).action_space, sub.world_model_env.model
        )
        for name, sub in robots.items()
    }
    configs = {
        name: backend.runtime_cfg(sub, copy.deepcopy(sub.world_model_env.model))
        for name, sub in robots.items()
    }
    first_name = robots.names[0]
    runtime = configs[first_name]
    if robots.multiple:
        build, args = backend.build_embodiments, configs
        spec = backend.embodiments_serving_spec(args)
    else:
        build, args = backend.build, runtime
        spec = backend.serving_spec(args)

    width = robots.run.rollout.placement.world_model_gpus_per_engine
    if width > 1:
        from rehearsal.serving.sglang.diffusion.launch import DiffusionSpec

        if not backend.supports_data_parallelism or not isinstance(spec, DiffusionSpec):
            raise ValueError(
                "Multi-GPU world models require a DP-capable DiffusionSpec."
            )
        spec = spec.with_replicas(width)

    engine = None
    if spec is not None:
        engine = launch(spec)
        owned.callback(engine.close)
    dtype = torch_dtype_from_precision(runtime.precision)
    built = build(args, dtype, engine=engine.endpoint) if engine else build(args, dtype)
    models = built if robots.multiple else {first_name: built}
    for model in models.values():
        owned.callback(model.close)
    for model in models.values():
        model.eval()
        model.requires_grad_(False)
    return EmbodimentWorldModels(models, converts), engine


@dataclass(frozen=True)
class RewardEndpoint:
    """Read-only scoring routes. A local plugin has no URLs."""

    urls: tuple[str, ...]


class RewardHost:
    """Either type of worker can own the process serving a GPU group."""

    role: str

    def __init__(self, cfg: Any, models: str, rank: int | None) -> None:
        self.cfg = cfg
        self.robots = EmbodimentConfigs(cfg)
        self.models_path = models
        self.rank = int(os.environ.get("RANK", 0)) if rank is None else int(rank)
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        devices = os.environ.get("REHEARSAL_ENGINE_DEVICES")
        if (
            devices
            and self.role == WORLD_MODEL
            and len(devices.split(","))
            != cfg.rollout.placement.world_model_gpus_per_engine
        ):
            raise RuntimeError(
                "The reserved GPU group does not match the engine width."
            )
        if devices and devices != visible:
            # Ray binds this process to the first bundle. The same reservation
            # owns the remaining devices. Bind before the first CUDA call.
            if visible != devices.split(",")[0] or torch.cuda.is_initialized():
                raise RuntimeError(
                    f"Cannot bind engine devices {devices!r} from {visible!r}."
                )
            os.environ["CUDA_VISIBLE_DEVICES"] = devices
        self.device_ids = tuple(filter(None, (devices or visible).split(",")))
        self._group_server: EngineHandle | None = None
        self._additional_servers: list[EngineHandle] = []
        torch.set_float32_matmul_precision(cfg.runner.float32_matmul_precision)

    def _log_dir(self) -> Path:
        return Path(str(self.cfg.runner.logger.log_path)) / "rollout_workers"

    def placement(self) -> dict[str, str] | None:
        """The physical GPUs of this actor, absent for in-process CPU tests."""
        import ray

        gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if not gpus or not ray.is_initialized():
            return None
        if "," in gpus and self.role not in (WORLD_MODEL, REWARD):
            raise RuntimeError(
                f"Expected one visible GPU per rollout actor, got {gpus!r}."
            )
        # Two Ray allocations can share an IP and each number their GPUs
        # from zero. Only actors on the same Ray node can share a server.
        return {"node": ray.get_runtime_context().get_node_id(), "gpus": gpus}

    def start_reward_server(self, gpus: str | None) -> str | None:
        if gpus is None:
            return None
        import ray

        from rehearsal.rewards.sglang.serve import run_server_section

        section, shape = run_server_section(self.cfg)
        index = len(self._servers())
        suffix = f"-{index}" if index else ""
        handle = launch(
            SRTLaunchSpec(
                cfg=section,
                shape=shape,
                host=ray.util.get_node_ip_address(),
                gpus=gpus,
                log_path=self._log_dir() / f"{self.role}{self.rank}-reward{suffix}.log",
                release_memory=self.role != REWARD,
            )
        )
        if self._group_server is None:
            self._group_server = handle
        else:
            self._additional_servers.append(handle)
        return handle.endpoint

    def start_reward_servers(
        self, starts: tuple[str | None, ...]
    ) -> tuple[str | None, ...]:
        """A DP engine can host multiple colocated single-GPU servers."""
        return tuple(self.start_reward_server(gpus) for gpus in starts)

    def _servers(self) -> list[EngineHandle]:
        return (
            []
            if self._group_server is None
            else [self._group_server, *self._additional_servers]
        )

    def wake_reward_server(self) -> None:
        for server in self._servers():
            server.wake()

    def sleep_reward_server(self) -> None:
        for server in self._servers():
            server.sleep()

    def stop_reward_server(self) -> None:
        with ExitStack() as close:
            for server in self._servers():
                close.callback(server.close)
            self._group_server = None
            self._additional_servers.clear()

    def deployment(self) -> dict[str, Any]:
        """Report owned processes only. External addresses stay private."""
        engine = getattr(self, "_engine", None)
        return {
            "role": self.role,
            "rank": self.rank,
            "pid": os.getpid(),
            "placement": self.placement(),
            "engine": engine.deployment() if engine else None,
            "reward_servers": [server.deployment() for server in self._servers()],
        }


class RewardController(RewardHost):
    """One managed SRT replica on dedicated GPUs, resident until shutdown."""

    role = REWARD

    def __init__(self, cfg: Any, *, models: str, rank: int | None = None) -> None:
        super().__init__(cfg, models, rank)

    def init(self) -> tuple[str, str]:
        placement = self.placement()
        if placement is None:
            raise RuntimeError("A dedicated reward server requires a GPU placement.")
        url = self.start_reward_server(placement["gpus"])
        if not url:
            raise RuntimeError("A dedicated reward server did not publish an endpoint.")
        return placement["node"], url

    def check_health(self) -> None:
        if self._group_server is None or not self._group_server.health():
            raise RuntimeError(f"Dedicated reward server {self.rank} is unavailable.")

    def shutdown(self) -> None:
        self.stop_reward_server()


def _reward_model(
    robots: EmbodimentConfigs, *, urls: tuple[str, ...]
) -> BaseRewardModel:
    """A local scorer or a client for each embodiment's protocol."""
    from rehearsal.rewards import build_reward_model
    from rehearsal.rollout.embodiment_models import EmbodimentRewardModels

    with ExitStack() as stack:
        models = {}
        for name, sub in robots.items():
            model = build_reward_model(sub, urls=urls)
            stack.callback(model.close)
            models[name] = model
        reward = EmbodimentRewardModels(models)
        stack.pop_all()
        return reward


def build_rollout_models(
    robots: EmbodimentConfigs,
    *,
    device: torch.device,
    reward_endpoint: RewardEndpoint,
) -> RolloutModels:
    """Build the policy and its local or server-backed scorer."""
    reward = _reward_model(robots, urls=reward_endpoint.urls)
    try:
        reward.requires_grad_(False)
        reward.eval()
        # A managed SRT starts parked. Never offload a client until the host
        # has resumed it. A local scorer is built ready and can free memory
        # before the policy loads when scoring is deferred.
        resident = not reward_endpoint.urls
        if resident and REWARD not in robots.run.rollout.phases[0]:
            reward.offload()
            resident = False
        policy = build_policy(robots, device)
    except BaseException:
        reward.close()
        raise
    return RolloutModels(
        policy=policy, reward=reward, device=device, reward_resident=resident
    )
