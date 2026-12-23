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

"""FSDP2 training engine: sharding, precision, AdamW, checkpoints, offload.

The engine knows nothing about the model. A policy backend names the units
to shard (transformer blocks and the like) and the optimizer group of each
parameter; the engine shards, steps and saves.

Sharding (``actor.fsdp_config.sharding_strategy``):

- ``full_shard``: FSDP2. Every unit gathers its parameters for the forward and
  again for the backward, and reduce-scatters its gradients, on every micro
  batch. Each gather is a point where the ranks wait for each other.
- ``no_shard``: every rank holds the whole model and its AdamW state (no FSDP).
  Gradients accumulate locally and are averaged across ranks once, at the
  optimizer step, in buckets. More memory per rank, far fewer collectives.

Sharding: FSDP2 needs one original dtype per sharded unit. Before a unit is
sharded, every submodule whose own parameters have another dtype than the
unit's majority (for example OpenPI's fp32 norms inside bf16 blocks) becomes
a unit of its own, so mixed-precision models need no per-model list.

Precision: AdamW updates the parameters in the dtype the backend built them
in. OpenPI builds FP32 parameters (master weights, FP32 gradients and AdamW
state) and computes its forward under bf16 autocast, as its rollout sampling
does.

Gradients are averaged over ranks by FSDP; callers scale a step-normalized
loss by the world size so the reduced gradient is the step's (see
:mod:`rehearsal.training.batch`).
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch import nn
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FSDPModule, fully_shard
from torch.distributed.tensor import DTensor

Sharding = Literal["full_shard", "no_shard"]
SHARDINGS = ("full_shard", "no_shard")
#: Gradient bytes averaged per collective under ``no_shard``.
REDUCE_BUCKET_BYTES = 256 * 2**20


@dataclass(frozen=True)
class OptimConfig:
    """Map each parameter group to its (optimizer role, learning rate)."""

    groups: dict[str, tuple[str, float]]
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    weight_decay: float = 0.01
    clip_grad: float = 1.0


def _own_dtypes(module: nn.Module) -> set[torch.dtype]:
    return {param.dtype for param in module.parameters(recurse=False)}


def _unmanaged_modules(module: nn.Module) -> list[nn.Module]:
    """``module`` and its descendants that no inner FSDP unit manages yet."""
    found, stack = [], [module]
    while stack:
        current = stack.pop()
        found.append(current)
        stack.extend(c for c in current.children() if not isinstance(c, FSDPModule))
    return found


def _tied_outside(root: nn.Module) -> Callable[[nn.Module], bool]:
    """Whether a submodule shares a parameter with a module outside it.

    Computed once, before sharding replaces parameters with new DTensors;
    module objects keep their identity through ``fully_shard``.
    """
    names: dict[int, str] = {}
    owners: dict[int, set[str]] = {}
    for name, module in root.named_modules(remove_duplicate=False):
        names.setdefault(id(module), name)
        for param in module.parameters(recurse=False):
            owners.setdefault(id(param), set()).add(name)
    tied: set[int] = set()
    for name, module in root.named_modules():
        for param in module.parameters():
            if any(
                owner != name and not owner.startswith(name + ".")
                for owner in owners[id(param)]
            ):
                tied.add(id(module))
                break
    return lambda module: id(module) in tied


def shard_units(
    root: nn.Module, units: Sequence[nn.Module], *, mesh, reshard_after_forward=True
) -> int:
    """Shard ``units`` then ``root``, splitting off minority-dtype submodules.

    A unit or submodule that shares a parameter with a module outside it
    (tied embeddings and output heads) is not sharded on its own: FSDP2 needs
    tied parameters in one group, so the enclosing unit keeps them.

    Returns:
        The number of ``fully_shard`` calls (units created).
    """
    count = 0
    tied = _tied_outside(root)

    def shard(module: nn.Module) -> None:
        nonlocal count
        members = _unmanaged_modules(module)
        dtypes = Counter(
            param.dtype for member in members for param in member.parameters(False)
        )
        if len(dtypes) > 1:
            majority = dtypes.most_common(1)[0][0]
            for child in members[1:]:
                own = _own_dtypes(child)
                if len(own) == 1 and majority not in own and not tied(child):
                    fully_shard(
                        child, mesh=mesh, reshard_after_forward=reshard_after_forward
                    )
                    count += 1
            leftover = {
                param.dtype
                for member in _unmanaged_modules(module)
                for param in member.parameters(False)
            }
            if len(leftover) > 1:
                raise ValueError(
                    f"{type(module).__name__} keeps parameters of dtypes {leftover} "
                    "that no submodule separates."
                )
        fully_shard(module, mesh=mesh, reshard_after_forward=reshard_after_forward)
        count += 1

    for unit in units:
        if not tied(unit):
            shard(unit)
    shard(root)
    return count


def _average_gradients(params: Sequence[nn.Parameter], world_size: int) -> None:
    """Average ``params``' gradients across ranks, in place.

    A parameter some rank produced no gradient for (unused in its forward)
    counts as zero there; one no rank produced a gradient for keeps none, so
    AdamW skips it as it would on one rank.
    """
    if not params:
        return
    present = torch.tensor(
        [p.grad is not None for p in params], dtype=torch.int32, device=params[0].device
    )
    dist.all_reduce(present)
    grads: dict[torch.dtype, list[torch.Tensor]] = {}
    for param, count in zip(params, present.tolist(), strict=True):
        if count == 0:
            continue
        if param.grad is None:
            param.grad = torch.zeros_like(param)
        grads.setdefault(param.grad.dtype, []).append(param.grad)
    for tensors in grads.values():
        bucket: list[torch.Tensor] = []
        size = 0
        for index, tensor in enumerate(tensors):
            bucket.append(tensor)
            size += tensor.numel() * tensor.element_size()
            if size >= REDUCE_BUCKET_BYTES or index == len(tensors) - 1:
                flat = torch._utils._flatten_dense_tensors(bucket)
                dist.all_reduce(flat)
                flat.div_(world_size)
                for grad, value in zip(
                    bucket, torch._utils._unflatten_dense_tensors(flat, bucket)
                ):
                    grad.copy_(value)
                bucket, size = [], 0


def _rename_state(state, name):
    """Translate model keys and optimizer parameter references together."""
    optim = state["optim"]
    return {
        "model": {name(k): v for k, v in state["model"].items()},
        "optim": {
            "state": {name(k): v for k, v in optim["state"].items()},
            "param_groups": [
                {**group, "params": [name(k) for k in group["params"]]}
                for group in optim["param_groups"]
            ],
        },
    }


class Fsdp2Engine:
    """One sharded or replicated module with an optimizer per active role.

    Args:
        module: The model, built on the target device in its training dtypes.
        units: Submodules to shard as units (each is sharded before ``module``);
            unused under ``no_shard``.
        group_of: Maps a trainable parameter's name to its optimizer group.
        optim: Optimizer settings.
        device: The rank's device.
        reshard_after_forward: Free gathered parameters after the forward
            (less memory) or keep them for the backward (one all-gather less).
        sharding: ``full_shard`` (FSDP2) or ``no_shard`` (see the module
            docstring).
    """

    def __init__(
        self,
        module: nn.Module,
        *,
        units: Sequence[nn.Module],
        group_of: Callable[[str], str],
        optim: OptimConfig,
        device: torch.device,
        reshard_after_forward: bool = True,
        sharding: Sharding = "full_shard",
    ) -> None:
        self.device = device
        self.sharding = sharding
        self.optim_config = optim
        self.world_size = dist.get_world_size()
        if sharding == "full_shard":
            self.mesh = init_device_mesh(device.type, (self.world_size,))
            self.unit_count = shard_units(
                module,
                units,
                mesh=self.mesh,
                reshard_after_forward=reshard_after_forward,
            )
        else:
            # Ranks build the same weights; rank 0's are the reference.
            for tensor in [*module.parameters(), *module.buffers()]:
                dist.broadcast(tensor.data, src=0)
            self.unit_count = 0
        self.module = module
        # A composite policy can preserve its on-disk parameter names when
        # submodules move. Rollout synchronization always uses live names.
        self._checkpoint_name = getattr(module, "checkpoint_name", str)
        groups: dict[str, list[nn.Parameter]] = {}
        for name, param in module.named_parameters():
            if param.requires_grad:
                groups.setdefault(group_of(name), []).append(param)

        by_role = defaultdict(list)
        for name, params in groups.items():
            role, lr = optim.groups[name]
            by_role[role].append({"params": params, "lr": lr, "name": name})

        self.optimizers = {
            role: torch.optim.AdamW(
                param_groups,
                betas=optim.betas,
                eps=optim.eps,
                weight_decay=optim.weight_decay,
                fused=device.type == "cuda",
            )
            for role, param_groups in by_role.items()
        }
        self.optimizer_steps = dict.fromkeys(self.optimizers, 0)
        self.offloaded = False
        #: Pinned host copies of the replicated state, reused by every offload.
        self._host: dict[tuple, torch.Tensor] = {}

    def step(self) -> dict[str, float]:
        """Synchronize once, then clip and step each optimizer independently."""
        if self.sharding == "no_shard" and self.world_size > 1:
            _average_gradients(
                [p for p in self.module.parameters() if p.requires_grad],
                self.world_size,
            )
        metrics = {}
        for role, optimizer in self.optimizers.items():
            params = [
                p
                for group in optimizer.param_groups
                for p in group["params"]
                if p.grad is not None
            ]
            norm = torch.nn.utils.clip_grad_norm_(params, self.optim_config.clip_grad)
            if isinstance(norm, DTensor):
                norm = norm.full_tensor()
            grad_norm = float(norm)
            skipped = not params or not math.isfinite(grad_norm)
            if not skipped:
                optimizer.step()
                self.optimizer_steps[role] += 1
            optimizer.zero_grad(set_to_none=True)
            metrics[f"train/{role}/grad_norm"] = grad_norm
            metrics[f"train/{role}/skipped_step"] = float(skipped)
            for group in optimizer.param_groups:
                metrics[f"train/lr/{group['name']}"] = float(group["lr"])
        return metrics

    # ----- checkpoints -----

    @contextmanager
    def _dcp_states(
        self, initialized: set[nn.Parameter] | None = None
    ) -> Iterator[None]:
        """Keep DCP from starting idle optimizers with a zero-gradient step.

        A temporary empty entry preserves every group and writes no tensors.
        On load, ``initialized`` names the parameters with saved moments.
        """
        original = {opt: opt.state for opt in self.optimizers.values()}
        inactive = []
        try:
            for opt, state in original.items():
                needed = state.keys()
                if initialized is not None:
                    needed = initialized.intersection(
                        p for group in opt.param_groups for p in group["params"]
                    )
                if not needed:
                    opt.state = {opt.param_groups[0]["params"][0]: {}}
                    inactive.append(opt)
                elif not needed <= state.keys():
                    # DCP allocates a fresh template only from empty state.
                    opt.state = defaultdict(dict)
            yield
            if initialized is not None:
                for opt in inactive:
                    opt.state.clear()
                original.clear()  # Keep the loaded states only after success.
        finally:
            for opt, state in original.items():
                opt.state = state

    def save(self, directory: Path) -> None:
        """Save model and optimizer state (DCP, which writes replicated tensors
        once); every rank calls it. Either sharding loads it."""
        with self._dcp_states():
            model_state, optim_state = get_state_dict(
                self.module, self.optimizers.values()
            )
        dcp.save(
            _rename_state(
                {"model": model_state, "optim": optim_state}, self._checkpoint_name
            ),
            checkpoint_id=str(directory / "dcp_checkpoint"),
        )

    def load(self, directory: Path) -> None:
        """Restore what :meth:`save` wrote; every rank calls it.

        A trainable parameter that never had a gradient (an output head the
        forward does not use) has no optimizer state, so the checkpoint holds
        none for it, while ``get_state_dict`` materializes state for every
        parameter: only the states the checkpoint holds are read, and the
        others are dropped, as they were when it was saved.
        """
        checkpoint = str(directory / "dcp_checkpoint")
        saved = set(
            dcp.FileSystemReader(checkpoint).read_metadata().state_dict_metadata
        )
        saved_params = {
            key.rsplit(".", 1)[0] for key in saved if key.startswith("optim.state.")
        }
        initialized = {
            p
            for name, p in self.module.named_parameters()
            if f"optim.state.{self._checkpoint_name(name)}" in saved_params
        }
        with self._dcp_states(initialized):
            model_state, optim_state = get_state_dict(
                self.module, self.optimizers.values()
            )
            names = {self._checkpoint_name(key): key for key in model_state}
            state = _rename_state(
                {"model": model_state, "optim": optim_state}, self._checkpoint_name
            )
            state["optim"]["state"] = {
                name: values
                for name, values in state["optim"]["state"].items()
                if all(f"optim.state.{name}.{key}" in saved for key in values)
            }
            dcp.load(state, checkpoint_id=checkpoint)
            state = _rename_state(state, names.__getitem__)
            set_model_state_dict(self.module, state["model"])
            # Not strict for the optimizer alone: those parameters have no state.
            set_optimizer_state_dict(
                self.module,
                self.optimizers.values(),
                state["optim"],
                options=StateDictOptions(strict=False),
            )

    def save_full_weights(self, path: Path) -> None:
        """Gather the full model state dict and write it from rank 0."""
        state = get_model_state_dict(
            self.module,
            options=StateDictOptions(full_state_dict=True, cpu_offload=True),
        )
        if dist.get_rank() == 0:
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({self._checkpoint_name(k): v for k, v in state.items()}, path)
        dist.barrier()

    def iter_full_parameters(self) -> Iterator[tuple[str, torch.Tensor]]:
        """Full (unsharded) parameters in a fixed order; a collective per tensor."""
        for name, param in self.module.named_parameters():
            yield name, param.full_tensor() if isinstance(param, DTensor) else param

    # ----- residency -----

    def offload(self) -> None:
        """Move parameters, gradients and optimizer state to CPU.

        Replicated state on a GPU goes to pinned host buffers kept for the
        next offload: a whole model and its AdamW state copy several times
        faster than to pageable memory.
        """
        if self.offloaded:
            return
        if self._pinned():
            for key, tensor in self._state_tensors():
                self._set(key, self._to_host(key, tensor))
            torch.cuda.synchronize(self.device)
        else:
            self.module.to("cpu")
            self._move_optimizer_state(torch.device("cpu"))
        self.offloaded = True
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def onload(self) -> None:
        """Bring everything :meth:`offload` moved back to the device."""
        if not self.offloaded:
            return
        if self._pinned():
            for key, tensor in self._state_tensors():
                self._set(key, tensor.to(self.device, non_blocking=True))
            torch.cuda.synchronize(self.device)
        else:
            self.module.to(self.device)
            self._move_optimizer_state(self.device)
        self.offloaded = False

    def _pinned(self) -> bool:
        return self.sharding == "no_shard" and self.device.type == "cuda"

    def _state_tensors(self) -> Iterator[tuple[tuple, torch.Tensor]]:
        """Every tensor :meth:`offload` moves, under a stable key."""
        for name, param in self.module.named_parameters():
            yield ("param", name), param.data
            if param.grad is not None:
                yield ("grad", name), param.grad
        for name, buffer in self.module.named_buffers():
            yield ("buffer", name), buffer.data
        names = {id(p): n for n, p in self.module.named_parameters()}
        for role, optimizer in self.optimizers.items():
            for param, state in optimizer.state.items():
                for key, value in state.items():
                    if isinstance(value, torch.Tensor) and value.ndim > 0:
                        yield ("optim", names[id(param)], role, key), value

    def _set(self, key: tuple, tensor: torch.Tensor) -> None:
        kind, name = key[0], key[1]
        if kind == "optim":
            param = self.module.get_parameter(name)
            role, field = key[2:]
            self.optimizers[role].state[param][field] = tensor
        elif kind == "param":
            self.module.get_parameter(name).data = tensor
        elif kind == "grad":
            self.module.get_parameter(name).grad = tensor
        else:
            self.module.get_buffer(name).data = tensor

    def _to_host(self, key: tuple, tensor: torch.Tensor) -> torch.Tensor:
        host = self._host.get(key)
        if host is None or host.shape != tensor.shape or host.dtype != tensor.dtype:
            host = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True)
            self._host[key] = host
        host.copy_(tensor, non_blocking=True)
        return host

    def _move_optimizer_state(self, device: torch.device) -> None:
        for optimizer in self.optimizers.values():
            for state in optimizer.state.values():
                for key, value in state.items():
                    if isinstance(value, torch.Tensor) and value.ndim > 0:
                        state[key] = value.to(device, non_blocking=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
