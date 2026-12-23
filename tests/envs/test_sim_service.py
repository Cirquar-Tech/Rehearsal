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

"""SimulatorProcess drives a child interpreter over its private socket.

The child here is a tiny standard-library server, run with this interpreter,
that speaks the documented protocol; no simulator is involved.
"""

from __future__ import annotations

import os
import sys
import textwrap
import time

import pytest

from rehearsal.envs.sim_service import SimulatorError, SimulatorProcess

SERVER = textwrap.dedent(
    """
    import os
    import sys
    import time
    import traceback
    from multiprocessing.connection import Client

    connection = Client(
        os.environ["REHEARSAL_SIM_ADDRESS"],
        family="AF_UNIX",
        authkey=bytes.fromhex(os.environ["REHEARSAL_SIM_AUTHKEY"]),
    )
    print("server connected", flush=True)
    while True:
        try:
            method, kwargs = connection.recv()
        except EOFError:
            break
        if method == "close":
            connection.send(("ok", None))
            break
        try:
            if method == "echo":
                result = {"kwargs": kwargs, "extra": os.environ.get("EXTRA")}
            elif method == "boom":
                raise KeyError("remote failure " + str(kwargs.get("tag")))
            elif method == "spawn":
                # A grandchild in the child's session, outliving its parent.
                import subprocess

                result = subprocess.Popen(
                    [sys.executable, "-c", "import time; time.sleep(600)"]
                ).pid
            elif method == "die":
                os._exit(3)
            elif method == "stall":
                # Cooperative: a stalled request still exits on close.
                if connection.poll(kwargs["seconds"]):
                    method, _ = connection.recv()
                    if method == "close":
                        connection.send(("ok", None))
                        break
                result = "late"
            else:
                raise AttributeError(method)
            connection.send(("ok", result))
        except Exception:
            connection.send(("error", traceback.format_exc()))
    connection.close()
    """
)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # A zombie still answers kill(0); it has exited.
    try:
        with open(f"/proc/{pid}/stat") as stat:
            return stat.read().split()[2] != "Z"
    except FileNotFoundError:
        return False


@pytest.fixture
def server(tmp_path):
    path = tmp_path / "server.py"
    path.write_text(SERVER)
    return [sys.executable, "-u", str(path)]


def test_call_returns_the_result_and_close_stops_the_child(server, tmp_path):
    log = tmp_path / "child.log"
    process = SimulatorProcess(
        server, env={"EXTRA": "value"}, log_path=log, start_timeout=60
    )
    pid = process.pid
    socket_dir = process._directory
    try:
        assert process.call("echo", a=1, b=[2, 3]) == {
            "kwargs": {"a": 1, "b": [2, 3]},
            "extra": "value",
        }
        # The connection stays usable across calls.
        assert process.call("echo")["kwargs"] == {}
    finally:
        process.close()
    assert not _alive(pid)
    assert not os.path.exists(socket_dir)
    assert "server connected" in log.read_text()
    with pytest.raises(SimulatorError, match="closed"):
        process.call("echo")
    # Closing twice is harmless.
    process.close()


def test_remote_exception_carries_the_traceback(server):
    with SimulatorProcess(server, start_timeout=60) as process:
        with pytest.raises(SimulatorError) as error:
            process.call("boom", tag="xyz")
        message = str(error.value)
        assert "Simulator boom failed" in message
        assert "Traceback" in message and "KeyError" in message
        assert "remote failure xyz" in message
        # The server survives a raising request.
        assert process.call("echo", ok=True)["kwargs"] == {"ok": True}


def test_child_exiting_before_connecting_is_reported(tmp_path):
    started = time.monotonic()
    with pytest.raises(SimulatorError, match="exited with 7 before connecting"):
        SimulatorProcess(
            [sys.executable, "-c", "import sys; sys.exit(7)"], start_timeout=60
        )
    assert time.monotonic() - started < 30


def test_child_that_never_connects_times_out(tmp_path):
    with pytest.raises(SimulatorError, match="did not connect within"):
        SimulatorProcess(
            [sys.executable, "-c", "import time; time.sleep(60)"], start_timeout=2
        )


def test_child_dying_during_a_call_is_a_simulator_error(server):
    process = SimulatorProcess(server, start_timeout=60)
    pid = process.pid
    try:
        with pytest.raises(SimulatorError, match="exited with 3 during die"):
            process.call("die")
        # The connection is gone, but close() still cleans up.
    finally:
        process.close()
    assert not _alive(pid)


def test_call_timeout_kills_the_child(server):
    process = SimulatorProcess(server, start_timeout=60, call_timeout=1.5)
    pid = process.pid
    started = time.monotonic()
    with pytest.raises(SimulatorError, match="exceeded 1.5s"):
        process.call("stall", seconds=60)
    assert time.monotonic() - started < 30
    assert not _alive(pid)
    with pytest.raises(SimulatorError, match="closed"):
        process.call("echo")


def test_close_kills_a_lingering_grandchild(server):
    process = SimulatorProcess(server, start_timeout=60)
    try:
        grandchild = process.call("spawn")
        assert _alive(grandchild)
    finally:
        process.close()
    # The child exited cleanly on close; its session must not outlive it.
    deadline = time.monotonic() + 10
    while _alive(grandchild) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not _alive(grandchild)
