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

"""Batch action and bootstrap requests separately on one rollout executor."""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, cast

import torch

from rehearsal.core.observation import EMBODIMENTS
from rehearsal.core.policy import BasePolicy
from rehearsal.core.world_model_io import batch_signature, stack_nested
from rehearsal.services.executor import BatchedService


@dataclass
class PolicyAct:
    """The policy's chunk for one branch.

    Attributes:
        actions: The action chunk, ``[P, A]``, on the CPU.
        logprob: Log-probability of the chunk (the float32 sum over its action
            elements, as the backend's ``forward_rows`` computes it), a scalar.
        value: The critic's float32 value of the observation, or ``None``.
        policy_inputs: This chunk's training-forward inputs, on the CPU, each
            tensor with storage of its own.
        version: Weight version of the policy that acted.
    """

    actions: torch.Tensor
    logprob: torch.Tensor
    value: torch.Tensor | None
    policy_inputs: dict[str, Any]
    version: int


def _to_cpu(inputs: Mapping[str, Any], path: str = "") -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in inputs.items():
        name = f"{path}{key}"
        if isinstance(value, Mapping):
            result[key] = _to_cpu(value, f"{name}.")
        elif isinstance(value, torch.Tensor):
            result[key] = value.detach().cpu()
        else:
            raise TypeError(
                f"Policy input {name!r} is a {type(value).__name__}; training "
                "inputs must be tensors or mappings of them."
            )
    return result


def _row(inputs: Mapping[str, Any], index: int, rows: int) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in inputs.items():
        if isinstance(value, Mapping):
            result[key] = _row(value, index, rows)
            continue
        # A clone, so serializing one row never carries the whole batch.
        result[key] = value[index].clone()
    return result


def split_policy_outputs(
    actions: Any, result: Mapping[str, Any], *, rows: int, version: int
) -> list[PolicyAct]:
    """One :class:`PolicyAct` per row of a ``predict_action_batch`` result.

    ``result`` carries ``prev_logprobs`` (any shape with ``rows`` leading),
    optional ``prev_values`` (one per row) and ``forward_inputs``.
    """
    actions = torch.as_tensor(actions).detach().cpu()
    logprobs = result["prev_logprobs"]
    # Same order as forward_rows: cast to float32, then sum over the chunk.
    logprobs = logprobs.detach().float().reshape(rows, -1).sum(dim=-1).cpu()
    values = result.get("prev_values")
    if values is not None:
        values = values.detach().float().reshape(rows).cpu()
    inputs = _to_cpu(result.get("forward_inputs") or {})
    return [
        PolicyAct(
            actions=actions[index].clone(),
            logprob=logprobs[index].clone(),
            value=None if values is None else values[index].clone(),
            policy_inputs=_row(inputs, index, rows),
            version=int(version),
        )
        for index in range(rows)
    ]


@dataclass(frozen=True)
class _Request:
    operation: Literal["act", "value"]
    observation: dict[str, Any]
    sampling_seed: int | None = None


class LocalPolicyService(BatchedService[_Request, PolicyAct | torch.Tensor]):
    """The rollout policy in this process, batching branches' observations.

    Action and value batches take turns on the same device.

    Args:
        policy: The rollout policy.
        max_batch: Largest batch of branches per call.
        max_delay_s: Longest a branch waits for its batch to fill.
        device: The policy's device.
        mode: ``predict_action_batch`` mode (``train`` samples with noise).
    """

    def __init__(
        self,
        policy: BasePolicy,
        *,
        max_batch: int,
        max_delay_s: float,
        device: str | torch.device | None = None,
        mode: str = "train",
    ) -> None:
        super().__init__(
            name="policy",
            max_batch=max_batch,
            max_delay_s=max_delay_s,
            max_concurrency=1,
            device=device,
        )
        self.policy = policy
        self.mode = mode
        #: Weight version stamped on every act; the weight sync sets it.
        self.version = 0

    async def act(
        self, observation: dict[str, Any], *, sampling_seed: int | None = None
    ) -> PolicyAct:
        """Sample a chunk for one branch.

        ``observation`` is the branch's policy observation with a leading
        batch axis of one (lists hold one item), as ``stack_nested`` joins.
        """
        return cast(
            PolicyAct, await self._submit(_Request("act", observation, sampling_seed))
        )

    async def value(self, observation: dict[str, Any]) -> torch.Tensor:
        """Evaluate the branch's last observation without sampling an action."""
        return cast(torch.Tensor, await self._submit(_Request("value", observation)))

    def _batch_key(self, item: _Request) -> Any:
        # A first observation from the dataset and the world model's frames
        # may differ in size; only equal shapes stack. In a run over several
        # embodiments a batch holds one embodiment's branches.
        obs = item.observation
        # Keep seeded and unseeded calls separate, but batch different seeds.
        return (
            item.operation,
            item.sampling_seed is not None,
            tuple(obs[EMBODIMENTS]),
            batch_signature(obs),
        )

    def _run_batch_blocking(
        self, items: list[_Request]
    ) -> list[PolicyAct] | list[torch.Tensor]:
        obs = stack_nested([item.observation for item in items])
        if items[0].operation == "value":
            started = time.perf_counter()
            values = self.policy.predict_value_batch(env_obs=obs)
            values = values.detach().float().reshape(len(items)).cpu()
            self._add_timing(
                {
                    "value_items": len(items),
                    "value_batches": 1,
                    "value_time": time.perf_counter() - started,
                }
            )
            return [value.clone() for value in values]

        version = self.version
        kwargs = {}
        if items[0].sampling_seed is not None:
            kwargs["sampling_seeds"] = [cast(int, item.sampling_seed) for item in items]
        actions, result = self.policy.predict_action_batch(
            env_obs=obs, mode=self.mode, **kwargs
        )
        return split_policy_outputs(actions, result, rows=len(items), version=version)
