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

"""A logical WM engine. Ray manages its lifetime and HTTP carries inference.

The manager opens and closes each phase across both pools. Batching lives
here so requests from different policy workers can share the same batch.
"""

from __future__ import annotations

from contextlib import ExitStack
from typing import Any

import torch

from rehearsal.registry import resolve
from rehearsal.rollout.models import RewardHost, build_world_model
from rehearsal.rollout.worker import DEFAULT_MODELS, _device
from rehearsal.services.world_model import LocalWorldModelService
from rehearsal.serving.client import Endpoint
from rehearsal.serving.sglang.launcher import EngineHandle
from rehearsal.serving.wm_http import WorldModelServer


class WorldModelWorker(RewardHost):
    """Own one frozen world model and its service, never a rollout policy."""

    role = "world_model"

    def __init__(
        self, cfg: Any, *, models: str = DEFAULT_MODELS, rank: int | None = None
    ) -> None:
        super().__init__(cfg, models, rank)
        self._owned = ExitStack()
        self._awake: bool | None = None
        self._engine: EngineHandle | None = None

    def init(self, router: Endpoint | None = None, engine_id: int = 0) -> Endpoint:
        with ExitStack() as owned:
            device = _device()
            options = self.cfg.rollout.services.world_model
            if self.models_path == DEFAULT_MODELS:
                self.model, self._engine = build_world_model(self.robots, owned)
                convert = None
                if self._engine is not None and self._engine.sleeping:
                    self._awake = False
            else:
                build = resolve(self.models_path, registry={}, kind="rollout models")
                injected = build(
                    self.cfg,
                    device=device,
                    log_dir=self._log_dir(),
                    name=f"{self.role}{self.rank}",
                )
                self.model, convert = injected.world_model, injected.convert
                owned.callback(self.model.close)
                injected.close()
            self.service = LocalWorldModelService(
                self.model,
                convert=convert,
                max_batch=options.max_batch,
                max_delay_s=options.max_delay_ms / 1000,
                max_concurrency=options.max_concurrency,
                device=device,
            )
            owned.callback(self.service.close)
            replicas = self.cfg.rollout.placement.world_model_gpus_per_engine
            micro_batch = self.robots.first.world_model.inference_micro_batch_size
            self._server = WorldModelServer(
                self.service.step,
                router=router,
                engine_id=engine_id,
                replicas=replicas,
                micro_batch=micro_batch,
                protocols=self.robots.names,
                # One micro-batch running and one waiting on each replica.
                capacity=replicas * micro_batch * 2,
                max_bytes=options.max_bytes,
                max_response_bytes=options.max_response_bytes,
                timeout=options.request_timeout_s,
            )
            owned.callback(self._server.close)
            self._owned = owned.pop_all()
            return self._server.endpoint

    def wake(self) -> None:
        if not self._awake:
            if self._engine is not None:
                self._engine.wake()
            self.model.reload()
            self._awake = True
            self._server.set_ready(True)

    def take_metrics(self) -> dict[str, float]:
        return {**self.service.take_metrics(), **self._server.take_metrics()}

    def sleep(self) -> None:
        if self._awake is False:
            return
        self._server.set_ready(False)
        self._awake = None  # stop admission until the release is acknowledged
        self.model.offload()
        if self._engine is not None:
            self._engine.sleep()
        self._awake = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def shutdown(self) -> None:
        try:
            self._owned.close()
        finally:
            self._awake = False
            self.stop_reward_server()
