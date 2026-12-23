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

"""The framework's logger.

Every process of a run (the driver, the trainer ranks, the rollout workers)
calls :func:`setup_logging` once: the ``rehearsal`` logger and its children
(``logging.getLogger(__name__)`` in any ``rehearsal`` module) write one line per
event to stdout as ``[time] file:line - message``, as slime's do. The level
is INFO; ``REHEARSAL_LOG_LEVEL=DEBUG`` adds the rollout phases' timings. Ray
forwards the workers' lines to the driver's console and collapses lines that
several workers print alike.
"""

import logging
import os
import sys
import warnings

FORMAT = "[%(asctime)s] %(filename)s:%(lineno)d - %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
#: ``ray.init(runtime_env=...)``: every worker process of the job sets up its
#: logger before it runs anything.
RAY_RUNTIME_ENV = {"worker_process_setup_hook": "rehearsal.utils.logging.setup_logging"}


def get_logger() -> logging.Logger:
    """The ``rehearsal`` logger."""
    return logging.getLogger("rehearsal")


def setup_logging() -> logging.Logger:
    """Give this process's ``rehearsal`` logger its stdout handler (once) and
    level, and hide the known third-party warnings; returns the logger."""
    logger = get_logger()
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(FORMAT, datefmt=DATE_FORMAT))
        logger.addHandler(handler)
    logger.setLevel(os.environ.get("REHEARSAL_LOG_LEVEL", "INFO").upper())
    # Hydra gives the root logger a handler of its own format.
    logger.propagate = False
    filter_known_warnings()
    return logger


def filter_known_warnings() -> None:
    """Third-party warnings checked to need no action here."""
    # Ray's notice of a future default: actors with num_gpus=0 keeping the
    # node's visible devices. The CPU-only actors here rely on today's
    # default (no visible device); opting in would change it.
    warnings.filterwarnings(
        "ignore", message="Tip: In future versions of Ray", category=FutureWarning
    )
    # FSDP2 warns on every forward of a unit whose output is a view (the Pi05
    # action projections, the policy itself), whether or not anything changes
    # that view in place; nothing here does (checked, including openpi's
    # embed_suffix). "once" would not hold: any catch_warnings()
    # resets the registry it is kept in. Check again when a forward changes.
    warnings.filterwarnings(
        "ignore",
        message="FSDP2-wrapped module .* returned a view tensor",
        category=UserWarning,
    )
