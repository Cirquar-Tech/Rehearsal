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

"""Listening ports that are still free when their owner binds them.

A bind-to-zero probe returns a port of the kernel's automatic range, and the
kernel may hand that port to the next bind-to-zero or outgoing connection of
any process. An owner that binds late (SGLang, after loading its model) or in
another process (rank 0 of a process group, after the driver probed) can then
find it taken. :func:`reserve_port` picks outside that range and outside the
ports ``ray start`` gives its workers, and probes on all addresses, as a
server binds: a port free on loopback may be taken on the node's address.
"""

from __future__ import annotations

import errno
import fcntl
import os
import random
import socket
import tempfile
from collections.abc import Iterable
from contextlib import ExitStack
from pathlib import Path
from typing import Any

#: The default worker ports of ``ray start``: a raylet hands them to the
#: workers it starts, in order.
RAY_WORKER_PORTS = (10002, 19999)


def ephemeral_port_range() -> tuple[int, int]:
    """Linux's automatic range, for bind-to-zero and outgoing connections."""
    bounds = tuple(
        int(value)
        for value in Path("/proc/sys/net/ipv4/ip_local_port_range").read_text().split()
    )
    if len(bounds) != 2:
        raise ValueError(f"Invalid Linux ephemeral port range: {bounds}.")
    return bounds


def port_candidates(
    ephemeral_range: tuple[int, int], reserved: Iterable[tuple[int, int]] = ()
) -> list[int]:
    """Shuffle the unprivileged ports outside ``ephemeral_range`` and every
    ``reserved`` range (inclusive bounds)."""
    low, high = ephemeral_range
    if not 1 <= low <= high <= 65535:
        raise ValueError(f"Invalid Linux ephemeral port range: {ephemeral_range}.")
    excluded = [(low, high), *reserved]
    ports = [
        port
        for port in range(1024, 65536)
        if not any(first <= port <= last for first, last in excluded)
    ]
    random.SystemRandom().shuffle(ports)
    return ports


def reserve_port(port_lock: Any = None) -> int:
    """A port nothing listens on, that automatic allocation cannot take.

    Args:
        port_lock: ``acquire(port) -> bool``; keeps the processes that share
            it from choosing the same port before any of them binds
            (:class:`ProcessPortLock` for the processes of one node).
    """
    for port in port_candidates(ephemeral_port_range(), (RAY_WORKER_PORTS,)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind(("0.0.0.0", port))
            except OSError as exc:
                if exc.errno in (errno.EADDRINUSE, errno.EACCES):
                    continue
                raise
            if port_lock is None or port_lock.acquire(port):
                return port
    raise RuntimeError("No listening port available outside the ephemeral range.")


class ProcessPortLock:
    """The ports this process holds against the other processes of its node.

    ``acquire`` takes an exclusive ``flock`` on a file named after the port.
    The kernel drops the lock when the process exits, so a crash leaves
    nothing to clean up; the empty files stay.

    Args:
        directory: Where the lock files live; by default a directory of this
            user under the node's temp directory.
    """

    def __init__(self, directory: str | Path | None = None) -> None:
        self.directory = Path(
            directory or Path(tempfile.gettempdir()) / f"rehearsal-ports-{os.getuid()}"
        )
        self._held: dict[int, int] = {}

    def acquire(self, port: int) -> bool:
        """Hold ``port`` until :meth:`release` or exit; ``False`` when another
        holder has it."""
        port = int(port)
        if port in self._held:
            return False
        self.directory.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(self.directory / str(port), os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(descriptor)
            return False
        self._held[port] = descriptor
        return True

    def release(self, port: int) -> None:
        descriptor = self._held.pop(int(port), None)
        if descriptor is not None:
            os.close(descriptor)


#: The ports of the servers and engines this process starts. Workers of one
#: node start theirs at the same time, and a server binds its port only after
#: it loaded its model; the lock keeps two of them from choosing one port.
NODE_PORTS = ProcessPortLock()


def leased_port(stack: ExitStack) -> int:
    """Reserve one port for a service and release it on failure or shutdown."""
    port = reserve_port(NODE_PORTS)
    stack.callback(NODE_PORTS.release, port)
    return port


def _scheduler_ports(stack: ExitStack, count: int) -> int:
    """Lease SGLang's contiguous scheduler ports as one unit or roll back."""
    if count == 1:
        return leased_port(stack)
    candidates = port_candidates(ephemeral_port_range(), (RAY_WORKER_PORTS,))
    available = set(candidates)
    for base in candidates:
        ports = range(base, base + count)
        if not available.issuperset(ports):
            continue
        with ExitStack() as leases:
            for port in ports:
                if not NODE_PORTS.acquire(port):
                    break
                leases.callback(NODE_PORTS.release, port)
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                    try:
                        probe.bind(("0.0.0.0", port))
                    except OSError as exc:
                        if exc.errno in (errno.EADDRINUSE, errno.EACCES):
                            break
                        raise
            else:
                stack.enter_context(leases.pop_all())
                return base
    raise RuntimeError(f"No block of {count} scheduler ports available.")


def engine_server_args(stack: ExitStack, dp_size: int = 1) -> dict[str, int]:
    """SGLang ``ServerArgs`` for an in-process engine's own ports.

    SGLang otherwise binds ports the kernel picks for the engine's process
    group and scheduler, which engines starting together on one node can take
    from each other (``EADDRINUSE``). These are reserved outside the automatic
    range and held against the node's other processes.
    """
    if type(dp_size) is not int or dp_size < 1:
        raise ValueError("dp_size must be a positive integer.")
    ports = {
        "master_port": leased_port(stack),
        "scheduler_port": _scheduler_ports(stack, dp_size),
    }
    if dp_size > 1:
        # Strict mode also validates SGLang's HTTP port, even in-process.
        ports.update(port=leased_port(stack), strict_ports=True)
    return ports
