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

"""Ports that stay free until their owner binds them."""

import socket
import subprocess
import sys
from contextlib import ExitStack

import pytest

from rehearsal.utils import ports


def test_candidates_leave_out_the_ephemeral_and_reserved_ranges():
    chosen = ports.port_candidates((32768, 60999), [(10002, 19999), (2000, 2999)])
    assert len(chosen) == len(set(chosen))
    assert all(1024 <= port <= 65535 for port in chosen)
    for low, high in [(32768, 60999), (10002, 19999), (2000, 2999)]:
        assert not any(low <= port <= high for port in chosen)
    assert {1024, 1999, 3000, 10001, 20000, 32767, 61000, 65535} <= set(chosen)
    with pytest.raises(ValueError, match="ephemeral port range"):
        ports.port_candidates((0, 100))


def test_a_reserved_port_is_outside_automatic_allocation_and_ray_workers():
    low, high = ports.ephemeral_port_range()
    for _ in range(20):
        port = ports.reserve_port()
        assert not low <= port <= high
        assert not ports.RAY_WORKER_PORTS[0] <= port <= ports.RAY_WORKER_PORTS[1]
        # Bindable on all addresses, as a server binds it.
        with socket.socket() as server:
            server.bind(("0.0.0.0", port))


def test_a_port_in_use_on_any_address_is_skipped(monkeypatch):
    """A listener on one address takes the port for a server on all of them;
    a probe of loopback alone would call it free."""
    with socket.socket() as probe:
        probe.bind(("0.0.0.0", 0))
        free = probe.getsockname()[1]
    with socket.socket() as listener:
        listener.bind(("127.0.0.2", 0))
        listener.listen()
        busy = listener.getsockname()[1]
        with socket.socket() as loopback:
            loopback.bind(("127.0.0.1", busy))  # free there
        monkeypatch.setattr(
            ports, "port_candidates", lambda bounds, reserved=(): [busy, free]
        )
        assert ports.reserve_port() == free


def test_a_port_lock_holds_ports_against_other_processes(tmp_path):
    lock = ports.ProcessPortLock(tmp_path)
    assert lock.acquire(4321)
    assert not lock.acquire(4321)

    def other(port):
        code = (
            "import sys; from rehearsal.utils.ports import ProcessPortLock; "
            "sys.exit(0 if ProcessPortLock(sys.argv[1]).acquire(int(sys.argv[2])) "
            "else 3)"
        )
        return subprocess.run(
            [sys.executable, "-c", code, str(tmp_path), str(port)], check=False
        ).returncode

    assert other(4321) == 3
    assert other(4322) == 0  # that process exited: its port is free again
    assert lock.acquire(4322)
    lock.release(4321)
    assert other(4321) == 0


def test_reserve_port_asks_the_lock(monkeypatch, tmp_path):
    with socket.socket() as first, socket.socket() as second:
        first.bind(("0.0.0.0", 0))
        second.bind(("0.0.0.0", 0))
        taken, free = first.getsockname()[1], second.getsockname()[1]
    monkeypatch.setattr(
        ports, "port_candidates", lambda bounds, reserved=(): [taken, free]
    )
    holder, mine = ports.ProcessPortLock(tmp_path), ports.ProcessPortLock(tmp_path)
    assert holder.acquire(taken)
    assert ports.reserve_port(mine) == free
    assert not holder.acquire(free)


def test_an_engine_gets_its_own_reserved_ports(monkeypatch, tmp_path):
    """SGLang would otherwise bind kernel-picked ports for the engine's process
    group and scheduler, which engines starting together can collide on."""
    monkeypatch.setattr(ports, "NODE_PORTS", ports.ProcessPortLock(tmp_path))
    low, high = ports.ephemeral_port_range()
    with ExitStack() as stack:
        first, second = ports.engine_server_args(stack), ports.engine_server_args(stack)
        assert set(first) == {"master_port", "scheduler_port"}
        chosen = [*first.values(), *second.values()]
        assert len(set(chosen)) == 4
        assert not any(low <= port <= high for port in chosen)
        # This process holds them against the node's other processes.
        assert not any(ports.ProcessPortLock(tmp_path).acquire(port) for port in chosen)
    other = ports.ProcessPortLock(tmp_path)
    for port in chosen:
        assert other.acquire(port)
        other.release(port)


def test_failed_second_reservation_releases_the_first(monkeypatch, tmp_path):
    lock = ports.ProcessPortLock(tmp_path)
    monkeypatch.setattr(ports, "NODE_PORTS", lock)
    with socket.socket() as probe:
        probe.bind(("0.0.0.0", 0))
        port = probe.getsockname()[1]
    monkeypatch.setattr(ports, "port_candidates", lambda *args: [port])
    with pytest.raises(RuntimeError, match="No listening port"), ExitStack() as stack:
        ports.engine_server_args(stack)
    assert lock.acquire(port)
    lock.release(port)
