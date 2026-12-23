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

"""Run ``sglang.launch_server`` for a reward model, tied to its parent.

Usage: ``python -I server.py <launch_server arguments>``, with the
environment of :func:`rehearsal.rewards.sglang.serve.server_environment`. The
arguments come from :func:`rehearsal.rewards.sglang.serve.server_arguments`; this
file only installs the parent guard, then hands over to SGLang's own command
line. It is run by file path and imports nothing from ``rehearsal``.

When ``REHEARSAL_SGLANG_PARENT_PID`` is set, the server's process group (SGLang's
scheduler and detokenizer processes included) exits with that process.
"""

from __future__ import annotations

import ctypes
import os
import runpy
import signal
import threading
import time


def _follow_parent(parent: int) -> None:
    """Terminate this process group when ``parent`` is gone."""

    def terminate(_signum=None, _frame=None):
        if os.getpgrp() == os.getpid():
            os.killpg(os.getpid(), signal.SIGKILL)
        os._exit(143)

    signal.signal(signal.SIGTERM, terminate)
    if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
        raise RuntimeError("Cannot install the reward server's parent guard.")

    def watch():
        while os.getppid() == parent:
            time.sleep(0.25)
        terminate()

    threading.Thread(target=watch, name="reward-server-parent", daemon=True).start()


def main() -> None:
    parent = os.environ.get("REHEARSAL_SGLANG_PARENT_PID")
    if parent:
        _follow_parent(int(parent))
    # sys.argv[1:] are the server arguments, as `python -m sglang.launch_server`
    # sees them.
    runpy.run_module("sglang.launch_server", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
