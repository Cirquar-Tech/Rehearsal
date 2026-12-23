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

"""A simulator running in its own interpreter, called like a local object.

Simulators pin dependencies (MuJoCo, robosuite, their own torch) that differ
from the training runtime, so each one runs as a child process of the caller,
in the simulator's interpreter, and is driven over a private Unix socket with
:mod:`multiprocessing.connection` (pickle; both ends are this user's own
processes). The child needs only the standard library to speak the protocol:

    request:  (method: str, kwargs: dict)
    response: ("ok", result) | ("error", formatted traceback)

The child reads ``REHEARSAL_SIM_ADDRESS`` and ``REHEARSAL_SIM_AUTHKEY`` (hex) from its
environment, connects, and serves requests until ``close``. See
``rehearsal/embodiments/robocasa/sim_server.py`` for a server.
"""

from __future__ import annotations

import os
import secrets
import shutil
import signal
import subprocess
import tempfile
import time
from collections.abc import Mapping, Sequence
from multiprocessing.connection import Listener
from pathlib import Path
from typing import Any


class SimulatorError(RuntimeError):
    """The simulator process failed or raised while serving a request."""


class SimulatorProcess:
    """Start ``command`` and call methods it serves.

    Args:
        command: The child's argv (its interpreter and server script).
        env: Environment variables added to this process's environment.
        log_path: The child's stdout/stderr go here (simulators print freely).
        start_timeout: Seconds to wait for the child to connect.
        call_timeout: Seconds one request may take before the child is killed.
    """

    def __init__(
        self,
        command: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
        log_path: str | Path | None = None,
        start_timeout: float = 600.0,
        call_timeout: float = 3600.0,
    ) -> None:
        self.call_timeout = float(call_timeout)
        self._directory = tempfile.mkdtemp(prefix="rehearsal-sim-")
        address = os.path.join(self._directory, "socket")
        authkey = secrets.token_bytes(32)
        self._listener = Listener(address, family="AF_UNIX", authkey=authkey)
        environment = {
            **os.environ,
            **(env or {}),
            "REHEARSAL_SIM_ADDRESS": address,
            "REHEARSAL_SIM_AUTHKEY": authkey.hex(),
        }
        self._log = open(log_path, "ab") if log_path else subprocess.DEVNULL
        self._process = subprocess.Popen(
            list(command),
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=self._log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self._connection = None
        try:
            self._connection = self._accept(start_timeout)
        except BaseException:
            self.close()
            raise

    def _accept(self, timeout: float):
        # Listener.accept blocks; poll the child so a crash is reported.
        self._listener._listener._socket.settimeout(1.0)
        deadline = time.monotonic() + timeout
        while True:
            try:
                return self._listener.accept()
            except TimeoutError:
                pass
            if self._process.poll() is not None:
                raise SimulatorError(
                    f"Simulator exited with {self._process.returncode} before "
                    "connecting; see its log."
                )
            if time.monotonic() > deadline:
                raise SimulatorError(f"Simulator did not connect within {timeout}s.")

    def call(self, method: str, **kwargs: Any) -> Any:
        """Run ``method(**kwargs)`` in the simulator and return its result."""
        if self._connection is None:
            raise SimulatorError("Simulator is closed.")
        self._connection.send((method, kwargs))
        deadline = time.monotonic() + self.call_timeout
        while not self._connection.poll(1.0):
            if self._process.poll() is not None:
                raise SimulatorError(
                    f"Simulator exited with {self._process.returncode} during "
                    f"{method}; see its log."
                )
            if time.monotonic() > deadline:
                self.close()
                raise SimulatorError(
                    f"Simulator {method} exceeded {self.call_timeout}s."
                )
        try:
            status, result = self._connection.recv()
        except (EOFError, OSError) as error:
            # A dead child's socket reads as ready, then ends.
            self._process.wait(timeout=10)
            raise SimulatorError(
                f"Simulator exited with {self._process.returncode} during "
                f"{method}; see its log."
            ) from error
        if status != "ok":
            raise SimulatorError(f"Simulator {method} failed:\n{result}")
        return result

    def _signal_group(self, signum: int) -> None:
        try:
            os.killpg(self._process.pid, signum)
        except ProcessLookupError:
            pass

    @property
    def pid(self) -> int:
        return self._process.pid

    def close(self) -> None:
        """Ask the child to exit, then stop its process group."""
        # A child that never connected cannot be asked; stop it at once.
        grace = 10 if self._connection is not None else 0
        if self._connection is not None:
            try:
                self._connection.send(("close", {}))
                self._connection.poll(10.0)
            except (OSError, EOFError):
                pass
            self._connection.close()
            self._connection = None
        if self._process.poll() is None:
            try:
                self._process.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                self._signal_group(signal.SIGTERM)
                try:
                    self._process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self._signal_group(signal.SIGKILL)
                    self._process.wait()
        # The child ran in its own session; stop anything it left behind.
        self._signal_group(signal.SIGKILL)
        self._listener.close()
        if self._log is not subprocess.DEVNULL:
            self._log.close()
            self._log = subprocess.DEVNULL
        shutil.rmtree(self._directory, ignore_errors=True)

    def __enter__(self) -> SimulatorProcess:
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()
