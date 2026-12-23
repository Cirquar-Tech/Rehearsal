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

"""One SGLang server of the reward model, run as a child process group.

The rollout worker starts the server on its own GPU, or on the GPUs of its
server group (``reward_model.server.gpus_per_server``, one pipeline stage per
GPU), with ``sglang.launch_server`` of :mod:`rehearsal.rewards.sglang.serve`; waits
until it generates; and, when the GPUs are shared with other models, releases
its memory until a rollout needs it. Stopping it ends the whole process group (SGLang's scheduler and detokenizer run in it),
so its GPU memory is free afterwards.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rehearsal.utils.ports import leased_port

if TYPE_CHECKING:
    from rehearsal.core.reward import SRTSpec

#: Seconds a server group has to exit after SIGTERM before it is killed.
STOP_TIMEOUT = 30


def group_alive(group: int) -> bool:
    try:
        os.killpg(group, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def stop_process_group(process: subprocess.Popen) -> None:
    """Terminate ``process``'s group and wait until all of it is gone."""
    group = process.pid
    # Let SRT drain its own workers. Signalling the entire group here makes
    # the parent interpret the scheduler exit as a crash during shutdown.
    process.terminate()
    killed = False
    deadline = time.monotonic() + STOP_TIMEOUT
    while True:
        process.poll()  # Reap the group leader, or it stays in the group.
        if not group_alive(group):
            return
        if time.monotonic() > deadline:
            if killed:
                raise RuntimeError(f"Process group {group} survived SIGKILL.")
            with contextlib.suppress(ProcessLookupError):
                os.killpg(group, signal.SIGKILL)
            killed = True
            deadline = time.monotonic() + STOP_TIMEOUT
        time.sleep(0.2)


@dataclass(frozen=True)
class SRTLaunchSpec:
    """Resolved server arguments and physical placement for one SRT host."""

    cfg: Any
    shape: SRTSpec
    host: str
    gpus: str
    log_path: Path
    release_memory: bool = True

    def open(self, stack: ExitStack) -> _SRT:
        from rehearsal.rewards.sglang.http import SglangServerClient, memory_tags
        from rehearsal.rewards.sglang.serve import server_command, server_environment

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        port = leased_port(stack)
        url = f"http://{self.host}:{port}"
        options = self.cfg.server.options
        with self.log_path.open("ab") as log:
            process = subprocess.Popen(
                server_command(self.cfg, host=self.host, port=port, shape=self.shape),
                env=server_environment(self.gpus, parent=os.getpid()),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        stack.callback(stop_process_group, process)
        client = SglangServerClient(
            [url],
            render=None,
            timeout=float(options.timeout_seconds),
            max_concurrency=1,
        )
        stack.callback(client.close)
        return _SRT(
            url,
            process,
            client,
            memory_tags(bool(options.release_weights)),
            self.log_path,
            gpus=self.gpus,
        )


@dataclass
class _SRT:
    """Host-only control plane. Scoring clients receive just the URL."""

    endpoint: str
    process: subprocess.Popen
    client: Any
    tags: dict
    log_path: Path
    ready: bool = False
    gpus: str = ""

    def deployment(self) -> dict[str, Any]:
        return {
            "url": self.endpoint,
            "pid": self.process.pid,
            "gpus": self.gpus,
            "alive": self.process.poll() is None,
        }

    def health(self) -> bool:
        from rehearsal.rewards.sglang.http import SglangRewardError

        timeout = self.client.timeout
        deadline = time.monotonic() + timeout
        while self.process.poll() is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                self.client._call(
                    "GET", self.endpoint, "/health_generate", timeout=remaining
                )
            except SglangRewardError:
                if self.ready:
                    return False
                time.sleep(max(0, min(2, deadline - time.monotonic())))
            else:
                if time.monotonic() > deadline:
                    break
                self.ready = True
                return True
        if self.ready:
            return False
        if self.process.returncode is not None:
            raise SglangRewardError(
                f"SRT exited with {self.process.returncode} while starting. See {self.log_path}."
            )
        raise SglangRewardError(
            f"SRT did not serve within {timeout:g} s. See {self.log_path}."
        )

    def sleep(self) -> None:
        self.client._post(self.endpoint, "/release_memory_occupation", self.tags)

    def wake(self) -> None:
        self.client._post(self.endpoint, "/resume_memory_occupation", self.tags)
