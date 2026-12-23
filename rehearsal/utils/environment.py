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

"""What a run ran in: the interpreter, every installed distribution and the
checkout, recorded in the run's log directory."""

from __future__ import annotations

import importlib.metadata
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any


def _git(root: Path, *args: str) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else None


def describe_environment(root: Path) -> dict[str, Any]:
    """The interpreter, the installed distributions and the checkout's revision
    (``None`` outside a git checkout)."""
    revision = _git(root, "rev-parse", "HEAD")
    return {
        "python": {"version": sys.version, "executable": sys.executable},
        "platform": platform.platform(),
        "rehearsal": {
            "revision": revision,
            "dirty": None
            if revision is None
            else bool(_git(root, "status", "--porcelain")),
        },
        "distributions": dict(
            sorted(
                (dist.metadata["Name"], dist.version)
                for dist in importlib.metadata.distributions()
            )
        ),
    }
