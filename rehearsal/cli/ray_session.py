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

"""Attach to an external Ray cluster, or start one owned by this process.

An owned cluster lives in its own temporary directory and stops when the
process that started it exits; nothing here ever stops a cluster it did not
start.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import time
from pathlib import Path


def init_ray(prefix: str) -> bool:
    """Attach to ``RAY_ADDRESS``, or start a one-node cluster this process owns.

    Returns whether the cluster is owned. Its temporary directory is short and
    under /tmp because Ray's socket paths live there and are length-limited.
    """
    import ray

    from rehearsal.utils.logging import RAY_RUNTIME_ENV

    if "RAY_ADDRESS" in os.environ:
        ray.init(address=os.environ["RAY_ADDRESS"], runtime_env=RAY_RUNTIME_ENV)
        return False
    ray.init(
        _temp_dir=tempfile.mkdtemp(prefix=prefix, dir="/tmp"),
        include_dashboard=False,
        runtime_env=RAY_RUNTIME_ENV,
    )
    return True


class RayError(RuntimeError):
    """Ray is unreachable, too small, or could not be started."""


def active_nodes(status: str) -> int:
    """Count active nodes in ``ray status`` output."""
    count, active = 0, False
    for line in status.splitlines():
        if line.startswith("Active:"):
            active = True
            continue
        match = re.match(r"^\s*(\d+) node_", line)
        if active and match:
            count += int(match.group(1))
        elif active and line and not line[0].isspace():
            active = False
    return count


def require_external_cluster(
    ray: Path, address: str, nodes: int, wait_seconds: float = 30.0
) -> None:
    """Fail unless the cluster at ``address`` has at least ``nodes`` active nodes.

    A head that has just started answers "No cluster status" for a few
    seconds, and worker nodes register one by one, so poll before failing.
    """
    deadline = time.monotonic() + wait_seconds
    while True:
        try:
            status = subprocess.run(
                [str(ray), "status", f"--address={address}"],
                capture_output=True,
                text=True,
                timeout=15,
                check=True,
            ).stdout
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            raise RayError(f"Unable to reach Ray at {address}.") from error
        found = active_nodes(status)
        if found >= nodes:
            return
        if time.monotonic() >= deadline:
            raise RayError(
                f"Ray has {found} active node(s), but the recipe requires {nodes}."
            )
        time.sleep(2)
