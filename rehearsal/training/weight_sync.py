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

"""Trainer-to-rollout weight sync, one bucket of parameters at a time.

The driver runs one round per bucket (:func:`sync_weights`):

1. every trainer rank gathers the bucket's full parameters (an FSDP
   collective, so every rank takes part) and packs them into one contiguous
   buffer per dtype;
2. every rollout worker copies its bucket into its policy;
3. the trainer frees the buffers when it packs the next bucket, or at the end.

Two transports carry a bucket:

- ``cuda_ipc`` (training and rollout share GPUs): each trainer rank packs on
  its GPU and passes CUDA IPC handles; each rollout worker opens the bucket
  packed on its own GPU. The weights never leave the GPU, as slime's
  colocated ``update_weights_from_tensor``.
- ``tensors``: trainer rank 0 packs on the CPU and every rollout worker
  receives the same buffers through Ray. It needs no shared GPU (CPU tests,
  separate GPU pools).

Parameters only: buffers are fixed by the checkpoint and the config. The
first sync of a run sends every parameter; later ones may send only the
trainable ones, since frozen parameters never change.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch.distributed.tensor import DTensor
from torch.multiprocessing.reductions import reduce_tensor

Transport = Literal["cuda_ipc", "tensors"]
TRANSPORTS = ("cuda_ipc", "tensors")
#: Index of the storage device in torch's rebuild_cuda_tensor arguments.
_REBUILD_DEVICE_ARG = 6


def plan_buckets(sizes: Iterable[tuple[str, int]], bucket_size: int) -> list[list[str]]:
    """Group names in order into buckets that close once they hold ``bucket_size``.

    The plan depends only on the names and sizes, so every trainer rank of the
    same model plans the same buckets.
    """
    buckets: list[list[str]] = [[]]
    held = 0
    for name, size in sizes:
        buckets[-1].append(name)
        held += size
        if held >= bucket_size:
            buckets.append([])
            held = 0
    return [bucket for bucket in buckets if bucket]


@dataclass(frozen=True)
class TensorSlot:
    """Where one tensor lives in its bucket's buffer of ``dtype``."""

    name: str
    dtype: torch.dtype
    shape: tuple[int, ...]
    offset: int
    numel: int


def device_uuid(device: torch.device | int | None = None) -> str:
    """The physical identity of a CUDA device, the same in every process."""
    return str(torch.cuda.get_device_properties(device).uuid)


def local_device_index(uuid: str) -> int:
    """This process's index of the CUDA device with ``uuid``."""
    for index in range(torch.cuda.device_count()):
        if device_uuid(index) == uuid:
            return index
    raise RuntimeError(
        f"CUDA device {uuid} is not visible to this process; a CUDA IPC weight "
        "sync needs each rollout worker on a trainer rank's GPU."
    )


@dataclass(frozen=True)
class WeightBucket:
    """One round of a sync.

    Attributes:
        index: The bucket's position; ``total`` buckets make the sync.
        version: Weight version of the sync.
        full: The sync sends every parameter (else only trainable ones).
        slots: The tensors and where they lie in the buffers.
        device_uuid: ``cuda_ipc``: the GPU holding the buffers.
        handles: ``cuda_ipc``: per dtype, how to rebuild the shared buffer.
        buffers: ``tensors``: per dtype, the buffer itself (CPU).
    """

    index: int
    total: int
    version: int
    full: bool
    slots: tuple[TensorSlot, ...]
    device_uuid: str | None = None
    handles: Mapping[torch.dtype, tuple[Callable[..., torch.Tensor], tuple]] | None = (
        None
    )
    buffers: Mapping[torch.dtype, torch.Tensor] | None = None

    def open(self) -> dict[torch.dtype, torch.Tensor]:
        """The bucket's buffers in this process."""
        if self.buffers is not None:
            return dict(self.buffers)
        index = local_device_index(self.device_uuid)
        opened = {}
        for dtype, (rebuild, args) in self.handles.items():
            args = list(args)
            args[_REBUILD_DEVICE_ARG] = index
            opened[dtype] = rebuild(*args)
        return opened


def _full(parameter: torch.Tensor) -> torch.Tensor:
    """The unsharded parameter; a collective for a sharded one."""
    if isinstance(parameter, DTensor):
        return parameter.full_tensor()
    return parameter


class WeightSender:
    """Packs a trainer's parameters into buckets, one round at a time.

    Every trainer rank builds one over the same module and exports the same
    bucket indices together.

    Args:
        module: The trainer's (sharded) module.
        transport: ``cuda_ipc`` or ``tensors``.
        bucket_size: Bytes per bucket; also the extra memory held per round.
        version: Weight version of the sync.
        device: Where ``cuda_ipc`` buckets are packed (the rank's GPU).
        publish: This rank returns its buckets (``cuda_ipc``: every rank;
            ``tensors``: one rank, the others only take part in gathering).
        trainable_only: Send only parameters that require grad.
    """

    def __init__(
        self,
        module: torch.nn.Module,
        *,
        transport: Transport,
        bucket_size: int,
        version: int,
        device: torch.device,
        publish: bool,
        trainable_only: bool = False,
    ) -> None:
        self.parameters = {
            name: parameter
            for name, parameter in module.named_parameters()
            if parameter.requires_grad or not trainable_only
        }
        # Logical sizes: a sharded parameter reports its full shape.
        sizes = [
            (name, math.prod(p.shape) * torch.empty((), dtype=p.dtype).element_size())
            for name, p in self.parameters.items()
        ]
        self.buckets = plan_buckets(sizes, bucket_size)
        self.transport = transport
        self.version = int(version)
        self.device = torch.device(device)
        self.publish = bool(publish)
        self.full = not trainable_only
        self._held: list[torch.Tensor] = []

    @property
    def total(self) -> int:
        return len(self.buckets)

    def export(self, index: int) -> WeightBucket | None:
        """Gather bucket ``index`` and pack it; ``None`` on a rank that does
        not publish. The previous bucket is freed first."""
        self.release()
        ipc = self.transport == "cuda_ipc"
        target = self.device if ipc else torch.device("cpu")
        tensors = [
            (name, _full(self.parameters[name]).detach())
            for name in self.buckets[index]
        ]
        if not self.publish:
            return None
        slots: list[TensorSlot] = []
        sizes: dict[torch.dtype, int] = {}
        for name, tensor in tensors:
            offset = sizes.get(tensor.dtype, 0)
            slots.append(
                TensorSlot(
                    name, tensor.dtype, tuple(tensor.shape), offset, tensor.numel()
                )
            )
            sizes[tensor.dtype] = offset + tensor.numel()
        buffers = {
            dtype: torch.empty(numel, dtype=dtype, device=target)
            for dtype, numel in sizes.items()
        }
        with torch.no_grad():
            for slot, (_, tensor) in zip(slots, tensors, strict=True):
                buffers[slot.dtype][slot.offset : slot.offset + slot.numel].copy_(
                    tensor.reshape(-1)
                )
        del tensors
        common = {
            "index": index,
            "total": self.total,
            "version": self.version,
            "full": self.full,
            "slots": tuple(slots),
        }
        if not ipc:
            return WeightBucket(**common, buffers=buffers)
        # The copies must be complete before another process reads the buffers.
        torch.cuda.synchronize(self.device)
        self._held = list(buffers.values())
        return WeightBucket(
            **common,
            device_uuid=device_uuid(self.device),
            handles={dtype: reduce_tensor(buffer) for dtype, buffer in buffers.items()},
        )

    def release(self) -> None:
        """Free the shared buffers of the last exported bucket."""
        if self._held:
            self._held = []
            torch.cuda.ipc_collect()


class WeightReceiver:
    """Copies buckets into a rollout policy's parameters.

    Every name sent must be a parameter of the policy with the same shape
    and arrive once; a full sync must cover every parameter.
    """

    def __init__(self, module: torch.nn.Module) -> None:
        self.targets = dict(module.named_parameters())
        self.received: set[str] = set()
        self.version: int | None = None
        self.full: bool | None = None

    def apply(self, bucket: WeightBucket) -> None:
        self.version, self.full = bucket.version, bucket.full
        buffers = bucket.open()
        with torch.no_grad():
            for slot in bucket.slots:
                # The trainer's and the rollout's models are built apart: their
                # parameter names and shapes must agree.
                target = self.targets.get(slot.name)
                if target is None or tuple(target.shape) != slot.shape:
                    have = None if target is None else tuple(target.shape)
                    raise ValueError(
                        f"Weight sync sent {slot.name} {slot.shape}; the policy "
                        f"has {have}."
                    )
                source = buffers[slot.dtype][slot.offset : slot.offset + slot.numel]
                target.copy_(source.view(slot.shape))
                self.received.add(slot.name)
        # The trainer frees the buffers after this returns: finish every copy.
        for buffer in buffers.values():
            if buffer.is_cuda:
                torch.cuda.synchronize(buffer.device)
        del buffers

    def finish(self) -> int:
        """The sync's weight version, after checking it is complete."""
        if self.full:
            missing = sorted(set(self.targets) - self.received)
            if missing:
                raise ValueError(f"Weight sync did not send: {missing[:5]}.")
        return self.version


def select_bucket(
    buckets: Sequence[WeightBucket | None], device: torch.device
) -> WeightBucket:
    """The bucket of one round meant for a rollout worker on ``device``.

    ``cuda_ipc``: the one packed on the worker's GPU. ``tensors``: the one
    published bucket.
    """
    published = [bucket for bucket in buckets if bucket is not None]
    if published[0].handles is None:
        return published[0]
    if device.type != "cuda":
        raise RuntimeError("A CUDA IPC weight sync needs a rollout worker on a GPU.")
    uuid = device_uuid(device)
    for bucket in published:
        if bucket.device_uuid == uuid:
            return bucket
    raise RuntimeError(
        "No trainer rank shares this rollout worker's GPU; the cuda_ipc weight "
        "sync needs training and rollout on the same GPUs (use tensors otherwise)."
    )


@dataclass(frozen=True)
class SyncOptions:
    """How the training loop syncs weights."""

    transport: Transport
    bucket_size: int


def sync_options(cfg: Any) -> SyncOptions:
    """Read the recipe's ``weight_syncer`` section.

    ``type`` is ``cuda_ipc`` (the default recipe) or ``tensors``; either takes
    the ``bucket_size`` of the type's own section.
    """
    kind = cfg.weight_syncer.type
    if kind not in ("cuda_ipc", "tensors"):
        raise ValueError(
            f"weight_syncer.type must be cuda_ipc or tensors, got {kind!r}."
        )
    size = int(cfg.weight_syncer[kind].bucket_size)
    if size <= 0:
        raise ValueError(f"weight_syncer.{kind}.bucket_size must be positive.")
    return SyncOptions(transport=kind, bucket_size=size)


def sync_weights(
    trainers: Any,
    rollouts: Any,
    *,
    version: int,
    transport: Transport,
    bucket_size: int,
    trainable_only: bool,
) -> dict[str, float]:
    """Move the trainer's weights into every rollout worker's policy.

    Args:
        trainers: The trainer ranks, as a worker pool (``each``).
        rollouts: The rollout workers, as a worker pool.
        version: The weight version the rollout policies adopt.
        transport: ``cuda_ipc`` or ``tensors``.
        bucket_size: Bytes per bucket.
        trainable_only: Send only trainable parameters (after the first sync).

    Returns:
        Sync metrics.
    """
    rollouts.each("begin_weight_sync", [()] * len(rollouts))
    totals = trainers.each(
        "begin_weight_sync",
        [(int(version), transport, int(bucket_size), bool(trainable_only))]
        * len(trainers),
    )
    try:
        for index in range(totals[0]):
            buckets = trainers.each("export_weight_bucket", [(index,)] * len(trainers))
            # Every worker reads the same round: hand it over once.
            shared = rollouts.share(buckets)
            rollouts.each("receive_weight_bucket", [(shared,)] * len(rollouts))
    finally:
        trainers.each("end_weight_sync", [()] * len(trainers))
    rollouts.each("end_weight_sync", [()] * len(rollouts))
    return {"perf/sync_buckets": float(totals[0])}
