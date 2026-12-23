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

"""One owner and one startup transaction for an SRT or Diffusion engine.

Only the host keeps this handle. An endpoint can be a URL or a local
scheduler client. It is safe to publish after health and initial release
have succeeded. Resource allocation belongs to the runtime's open method.
"""

from __future__ import annotations

import logging
import time
from contextlib import ExitStack
from typing import Any, Protocol

_LOGGER = logging.getLogger(__name__)


class Runtime(Protocol):
    @property
    def endpoint(self) -> Any: ...
    def health(self) -> bool: ...
    def sleep(self) -> None: ...
    def wake(self) -> None: ...


class LaunchSpec(Protocol):
    @property
    def release_memory(self) -> bool: ...
    def open(self, stack: ExitStack) -> Runtime:
        """Register cleanup on acquisition, even for a partially opened engine."""
        ...


class EngineHandle:
    """A host-local engine. Only acknowledged transitions change residency."""

    def __init__(self, runtime: Runtime, stack: ExitStack, release_memory: bool):
        self.endpoint = runtime.endpoint
        self._runtime = runtime
        self._stack = stack
        self._release_memory = release_memory
        self.sleeping = False
        self._closed = False

    def deployment(self) -> dict[str, Any]:
        """Collect optional runtime diagnostics without exposing the runtime."""
        report = getattr(self._runtime, "deployment", None)
        return {"sleeping": self.sleeping, **(report() if report else {})}

    def health(self) -> bool:
        return not self._closed and self._runtime.health()

    def sleep(self) -> None:
        if self._release_memory and not self.sleeping:
            self._runtime.sleep()
            self.sleeping = True

    def wake(self) -> None:
        if self.sleeping:
            self._runtime.wake()
            self.sleeping = False

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._stack.close()


def launch(spec: LaunchSpec) -> EngineHandle:
    """Open, check readiness and apply the initial memory policy atomically."""
    started = time.monotonic()
    resources = ExitStack()
    try:
        runtime = spec.open(resources)
        handle = EngineHandle(runtime, resources, spec.release_memory)
        if not handle.health():
            raise RuntimeError(
                f"{type(spec).__name__} failed its startup health check."
            )
        handle.sleep()
        _LOGGER.info(
            "%s ready in %.1f s, sleeping=%s",
            type(spec).__name__,
            time.monotonic() - started,
            handle.sleeping,
        )
        return handle
    except BaseException:
        resources.close()
        raise
