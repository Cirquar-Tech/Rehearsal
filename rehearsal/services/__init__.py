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

"""Model services the rollout function calls one branch at a time.

Each local service batches concurrent per-branch requests
(:class:`~rehearsal.services.batcher.AsyncBatcher`) and runs the model's blocking
batch call on its own threads, so many branches advance on one event loop.
"""

from rehearsal.services.batcher import AsyncBatcher, BatcherStats
from rehearsal.services.executor import BatchedService, ModelExecutor
from rehearsal.services.policy import LocalPolicyService, PolicyAct
from rehearsal.services.reward import RewardScore, RewardService
from rehearsal.services.world_model import (
    LocalWorldModelService,
    WorldModelClient,
    WorldModelStep,
)

__all__ = [
    "AsyncBatcher",
    "BatchedService",
    "BatcherStats",
    "LocalPolicyService",
    "LocalWorldModelService",
    "ModelExecutor",
    "PolicyAct",
    "RewardScore",
    "RewardService",
    "WorldModelClient",
    "WorldModelStep",
]
