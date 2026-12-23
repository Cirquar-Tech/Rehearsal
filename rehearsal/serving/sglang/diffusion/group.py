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

"""Stages that run each scheduler group once, sharing state across stages.

SGLang's executor hands a whole scheduler group (the requests whose sampling
signature matched) to every stage's ``run_grouped_requests`` in order. A
:class:`GroupStage` runs its work once for the group: the first stage of a
pipeline creates a :class:`GroupState` and attaches the same object to every
request's ``Req.extra``; later stages read and extend it, and the last stage
turns it into one output per request. SGLang's VLA pipeline (pi0.5) carries a
group context through its stages the same way.

A single request (``forward``, which SGLang's executor reaches through
``PipelineStage.__call__``) runs the same code as a group of one. A group
stage keeps its inputs and outputs in the group state, not in ``Req`` fields,
so the ``Req`` field checks of SGLang's standard stages do not apply to it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, ClassVar, Optional, Sequence

import torch
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.validators import (
    VerificationResult,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.utils.perf_logger import StageProfiler

logger = init_logger(__name__)

#: ``Req.extra`` key of the shared :class:`GroupState`.
GROUP_KEY = "wm_group"


@dataclass
class GroupState:
    """State one scheduler group shares across the stages of a pipeline.

    Attributes:
        request_ids: The group's request IDs, in scheduler order.
        values: Stage outputs by name; each stage documents what it reads and
            writes.
        timings: Seconds each stage took (synchronized when the pipeline
            records stage timings).
    """

    request_ids: tuple[str, ...]
    values: dict[str, Any] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)

    def __getitem__(self, name: str) -> Any:
        try:
            return self.values[name]
        except KeyError:
            raise KeyError(
                f"group state has no {name!r}; an earlier stage did not run"
            ) from None

    def __setitem__(self, name: str, value: Any) -> None:
        self.values[name] = value

    def __contains__(self, name: str) -> bool:
        return name in self.values

    def __len__(self) -> int:
        return len(self.request_ids)


def group_state(batches: Sequence[Req], *, create: bool = False) -> GroupState:
    """Return the group's shared state, creating it in the first stage.

    Args:
        batches: The group's requests.
        create: Attach a new state (the first stage of the pipeline).

    Raises:
        ValueError: The group is empty, or its requests do not share one state
            (the group changed between stages).
    """
    if not batches:
        raise ValueError("a scheduler group needs at least one request")
    if create:
        state = GroupState(tuple(str(batch.request_id) for batch in batches))
        for batch in batches:
            batch.extra[GROUP_KEY] = state
        return state
    states = {id(batch.extra.get(GROUP_KEY)) for batch in batches}
    state = batches[0].extra.get(GROUP_KEY)
    if state is None or len(states) != 1 or len(state) != len(batches):
        raise ValueError(
            "the requests of a group must share the state of the first stage"
        )
    return state


class GroupStage(PipelineStage):
    """A pipeline stage that runs each scheduler group once.

    Subclasses implement :meth:`forward_group`. It returns ``None`` (the
    requests continue to the next stage) or, in the last stage, one output per
    request.

    Attributes:
        creates_group: The first stage of the pipeline sets this; it attaches
            a new :class:`GroupState` to the group's requests.
        record_timings: Synchronize the device around the stage and record its
            duration in :attr:`GroupState.timings`.
    """

    creates_group: ClassVar[bool] = False
    record_timings: bool = False

    def forward_group(
        self, state: GroupState, batches: list[Req], server_args: ServerArgs
    ) -> Optional[list[Any]]:
        """Run the stage for one group (subclasses implement it)."""
        raise NotImplementedError

    def run_grouped_requests(
        self, batches: list[Req], server_args: ServerArgs
    ) -> list[Any]:
        state = group_state(batches, create=self.creates_group)
        name = self._active_profile_stage_name()
        warmup = all(getattr(batch, "is_warmup", False) for batch in batches)
        timed = self.record_timings and torch.cuda.is_available()
        if timed:
            torch.cuda.synchronize()
        began = time.perf_counter()
        with StageProfiler(
            name,
            logger=logger,
            metrics=batches[0].metrics,
            log_stage_start_end=not warmup and not server_args.comfyui_mode,
            perf_dump_path_provided=batches[0].perf_dump_path is not None,
        ):
            outputs = self.forward_group(state, list(batches), server_args)
        if timed:
            torch.cuda.synchronize()
        state.timings[name] = state.timings.get(name, 0.0) + time.perf_counter() - began
        if outputs is None:
            return list(batches)
        outputs = list(outputs)
        if len(outputs) != len(batches):
            raise RuntimeError(
                f"{name} returned {len(outputs)} outputs for {len(batches)} requests"
            )
        return outputs

    def forward(self, batch: Req, server_args: ServerArgs) -> Any:
        return self.run_grouped_requests([batch], server_args)[0]

    def verify_input(self, batch: Req, server_args: ServerArgs) -> VerificationResult:
        return VerificationResult()

    def verify_output(self, batch: Any, server_args: ServerArgs) -> VerificationResult:
        return VerificationResult()
