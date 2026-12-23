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

"""Model-neutral client that owns an SGLang Diffusion server of world-model replicas.

:class:`SGLangEngine` starts SGLang's scheduler and GPU-worker processes from the
caller's interpreter, submits one request per branch concurrently through
SGLang's asynchronous scheduler client so the scheduler can group them, and owns
the worker processes until :meth:`SGLangEngine.shutdown`. It knows nothing about
a model: a subclass names its SGLang plugin and pipeline and turns its own
branches into requests and replies into predictions.

Subclass hooks (overridable methods and class attributes):

* :attr:`SGLangEngine._plugin_module` / :attr:`SGLangEngine._pipeline_name`:
  the external-model package SGLang imports in every process and the
  registered pipeline;
* :meth:`SGLangEngine._build_requests`: validate the caller's branches and
  build one prepared SGLang request per branch (nothing is sent before it
  returns);
* :meth:`SGLangEngine._parse_outputs`: turn the replies into predictions;
* :attr:`SGLangEngine._error` / :attr:`SGLangEngine._timeout_error`: the
  exception types the engine raises (subclasses of :class:`SGLangServingError`
  and :class:`SGLangServingTimeout`);
* :meth:`SGLangEngine._create_backend`: the SGLang calls (tests substitute a
  fake).

The engine serves predictions only. The application keeps its own training
backend, reward and termination logic, and decides when the server sleeps and
wakes. This module imports neither Torch nor SGLang; SGLang is imported only
when a backend talks to it.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import multiprocessing as mp
import os
import socket
import threading
import time
import uuid
import weakref
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from multiprocessing.connection import wait
from pathlib import Path
from typing import Any, ClassVar

#: Environment variable naming the package SGLang imports in every process.
PLUGIN_ENV = "SGLANG_EXTERNAL_MODEL_PACKAGE"
#: Interval at which an in-flight request checks that the workers are alive.
WATCHDOG_INTERVAL_S = 1.0
#: SGLang ports the engine picks itself unless ``server_args`` names them.
PORT_ARGUMENTS = ("master_port", "scheduler_port")


class SGLangServingError(RuntimeError):
    """The SGLang serving engine failed or returned an error."""


class SGLangServingTimeout(SGLangServingError, TimeoutError):
    """A reply did not arrive within the engine's reply timeout."""


class SGLangServerBackend:
    """The SGLang Diffusion 0.5.22 calls an engine makes; tests substitute a fake.

    Constructing it points ``SGLANG_EXTERNAL_MODEL_PACKAGE`` at
    :attr:`plugin_module` for the workers SGLang spawns and imports the plugin
    in this process. Subclasses set the class attributes and add
    ``make_request`` for their own request type.

    Attributes:
        plugin_module: The external-model package SGLang imports.
        error: Exception raised when another plugin is already configured.
        label: Name used in that message (``"<label> needs <plugin>"``).
    """

    plugin_module: ClassVar[str] = ""
    error: ClassVar[type[SGLangServingError]] = SGLangServingError
    label: ClassVar[str] = "this engine"

    def __init__(self) -> None:
        import importlib

        if not self.plugin_module:
            raise TypeError(f"{type(self).__name__} must set plugin_module")
        current = os.environ.get(PLUGIN_ENV, "")
        if current and current != self.plugin_module:
            raise self.error(
                f"{PLUGIN_ENV}={current!r} is set; {self.label} needs {self.plugin_module!r}"
            )
        # Spawned SGLang workers import the plugin through this variable.
        os.environ[PLUGIN_ENV] = self.plugin_module
        # The registry may already have loaded external packages in this
        # process, so register the pipeline here directly as well.
        importlib.import_module(self.plugin_module)

    def build_server_args(self, **kwargs: Any) -> Any:
        """Create normalized ``ServerArgs`` the way ``DiffGenerator`` does."""
        from sglang.multimodal_gen.runtime.platforms.plugins import apply_plugin_hooks
        from sglang.multimodal_gen.runtime.server_args import ServerArgs

        apply_plugin_hooks()
        return ServerArgs.from_kwargs(**kwargs)

    def launch(self, server_args: Any, *, timeout_s: float) -> Iterator[Any]:
        """Yield each scheduler on spawn, then await readiness of every rank.

        SGLang's blocking launch_server returns handles only on success. Use
        its offline worker bootstrap directly so the caller owns each process
        even if another rank fails to start. The bootstrap installs SGLang's
        parent-death guard before initializing the platform.
        """
        from sglang.multimodal_gen.runtime.managers.worker_bootstrap import (
            SchedulerProcessSpec,
            ServerArgsPayload,
            bootstrap_scheduler_process,
        )
        from sglang.multimodal_gen.runtime.observability.metrics import (
            configure_metrics,
        )
        from sglang.multimodal_gen.runtime.utils.logging_utils import configure_logger

        configure_logger(server_args)
        if server_args.enable_metrics:
            configure_metrics()
        payload = ServerArgsPayload.capture(server_args)
        context = mp.get_context("spawn")
        deadline = time.monotonic() + timeout_s
        with contextlib.ExitStack() as pipes:
            pending = {}
            for rank in range(server_args.num_gpus):
                reader, writer = context.Pipe(duplex=False)
                pipes.enter_context(reader)
                with writer:
                    spec = SchedulerProcessSpec(
                        local_rank=rank,
                        rank=rank,
                        server_args=payload,
                        pipe_writer=writer,
                    )
                    worker = context.Process(
                        target=bootstrap_scheduler_process,
                        args=(spec,),
                        name=f"sglang-diffusionWorker-{rank}",
                        daemon=True,
                    )
                    worker.start()
                    yield worker
                pending[reader] = worker.name

            # An earlier rank may be blocked in collective initialization
            # when a later rank dies. Consume whichever pipe becomes ready.
            while pending:
                ready = wait(pending, timeout=max(0.0, deadline - time.monotonic()))
                if not ready:
                    raise self.error(
                        f"Scheduler startup timed out waiting for {list(pending.values())}"
                    )
                for reader in ready:
                    name = pending.pop(reader)
                    try:
                        reply = reader.recv()
                    except EOFError as error:
                        raise self.error(f"{name} exited before readiness") from error
                    if reply["status"] != "ready":
                        raise self.error(f"{name} failed to initialize: {reply}")

    def make_client(self) -> Any:
        """Return a private asynchronous scheduler client."""
        from sglang.multimodal_gen.runtime.scheduler_client import AsyncSchedulerClient

        return AsyncSchedulerClient()

    def max_timeout_s(self) -> int:
        """Largest reply timeout the scheduler client accepts."""
        from sglang.multimodal_gen.runtime.server_args import (
            MAX_SCHEDULER_RPC_TIMEOUT_S,
        )

        return int(MAX_SCHEDULER_RPC_TIMEOUT_S)

    def release_request(self) -> Any:
        """Control request that moves every registered module to CPU."""
        from sglang.multimodal_gen.runtime.entrypoints.post_training.io_struct import (
            ReleaseMemoryOccupationReqInput,
        )

        return ReleaseMemoryOccupationReqInput()

    def resume_request(self) -> Any:
        """Control request that moves the modules back to their GPUs."""
        from sglang.multimodal_gen.runtime.entrypoints.post_training.io_struct import (
            ResumeMemoryOccupationReqInput,
        )

        return ResumeMemoryOccupationReqInput()

    def shutdown_request(self) -> Any:
        """Control request that stops every scheduler."""
        from sglang.multimodal_gen.runtime.entrypoints.control_requests import (
            ShutdownReq,
        )

        return ShutdownReq()


def free_ports(count: int) -> list[int]:
    """Return ``count`` distinct ports the OS reports free right now.

    SGLang settles its default ports (master 30005, scheduler 5555 plus a
    small random offset) by checking them when its arguments are built, but
    engines started together on one host all see the defaults free and
    collide when they bind. Ports chosen by the OS from its ephemeral range
    keep concurrent engines apart.
    """
    sockets = []
    try:
        for _ in range(count):
            handle = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            handle.bind(("127.0.0.1", 0))
            sockets.append(handle)
        return [handle.getsockname()[1] for handle in sockets]
    finally:
        for handle in sockets:
            handle.close()


def _process_tree(processes: Iterable[Any]) -> list[Any]:
    """Track descendants only. Multiprocessing joins the direct children."""
    try:
        import psutil
    except ImportError:  # pragma: no cover - psutil ships with SGLang
        return []
    handles = []
    for process in processes:
        pid = getattr(process, "pid", None)
        # Once a worker is reaped the OS can reuse its PID for another job.
        if pid is None or not _alive(process):
            continue
        try:
            root = psutil.Process(pid)
            handles.extend(root.children(recursive=True))
        except psutil.Error:
            continue
    return handles


def terminate_process_tree(
    processes: Sequence[Any],
    timeout_s: float = 30.0,
    *,
    descendants: Sequence[Any] | None = None,
) -> list[int]:
    """Stop processes and every descendant, escalating from join to SIGKILL.

    Descendants (for example compiler workers) are collected before anything
    is signalled, since they are re-parented once their parent exits.

    Returns:
        PIDs that were still alive after SIGKILL (normally empty).
    """
    if descendants is None:
        descendants = _process_tree(processes)
    deadline = time.monotonic() + max(0.0, timeout_s)
    for process in processes:
        with contextlib.suppress(Exception):
            process.join(timeout=max(0.0, deadline - time.monotonic()))
    for process in processes:
        with contextlib.suppress(Exception):
            if process.is_alive():
                process.terminate()
    for process in processes:
        with contextlib.suppress(Exception):
            process.join(timeout=5.0)
    try:
        import psutil
    except ImportError:  # pragma: no cover - psutil ships with SGLang
        psutil = None
    if psutil is not None and descendants:
        alive = [handle for handle in descendants if handle.is_running()]
        for handle in alive:
            with contextlib.suppress(psutil.Error):
                handle.terminate()
        _, alive = psutil.wait_procs(alive, timeout=5.0)
        for handle in alive:
            with contextlib.suppress(psutil.Error):
                handle.kill()
        _, alive = psutil.wait_procs(alive, timeout=5.0)
        survivors = [handle.pid for handle in alive]
    else:
        survivors = []
    for process in processes:
        with contextlib.suppress(Exception):
            if process.is_alive():
                process.kill()
                process.join(timeout=5.0)
    survivors.extend(
        process.pid
        for process in processes
        if _alive(process) and process.pid not in survivors
    )
    return survivors


def _alive(process: Any) -> bool:
    try:
        return bool(process.is_alive())
    except Exception:  # pragma: no cover - a reaped handle
        return False


def _gpu_memory_by_pid() -> dict[int, int]:
    """Best-effort snapshot. Drivers without per-process accounting yield null."""
    try:
        import pynvml
    except ImportError:
        return {}
    memory: Counter[int] = Counter()
    try:
        pynvml.nvmlInit()
        try:
            for index in range(pynvml.nvmlDeviceGetCount()):
                handle = pynvml.nvmlDeviceGetHandleByIndex(index)
                for process in pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
                    if process.usedGpuMemory is not None:
                        memory[process.pid] += process.usedGpuMemory
        finally:
            pynvml.nvmlShutdown()
    except pynvml.NVMLError:
        return {}
    return dict(memory)


class EngineResources:
    """Processes, event loop and client an engine owns (finalizer-safe).

    Args:
        thread_name: Name of the client event-loop thread.
    """

    def __init__(self, thread_name: str = "sglang-client") -> None:
        self.processes: list[Any] = []
        self.loop: asyncio.AbstractEventLoop | None = None
        self.thread: threading.Thread | None = None
        self.client: Any = None
        self.server_args: Any = None
        self.backend: Any = None
        self.model_directories = contextlib.ExitStack()
        self.closed = False
        self.lock = threading.Lock()
        self.thread_name = thread_name

    def start_loop(self) -> None:
        """Run a private event loop in a daemon thread."""
        self.loop = asyncio.new_event_loop()
        ready = threading.Event()

        def run() -> None:
            asyncio.set_event_loop(self.loop)
            ready.set()
            self.loop.run_forever()

        self.thread = threading.Thread(target=run, name=self.thread_name, daemon=True)
        self.thread.start()
        ready.wait()

    def run(self, coroutine: Any, timeout_s: float | None = None) -> Any:
        """Run a coroutine on the private loop and wait for its result."""
        future = asyncio.run_coroutine_threadsafe(coroutine, self.loop)
        try:
            return future.result(timeout=timeout_s)
        except BaseException:
            future.cancel()
            raise

    def close(self, timeout_s: float = 30.0) -> list[int]:
        """Stop the server and the process tree once; return surviving PIDs."""
        with self.lock:
            if self.closed:
                return []
            self.closed = True
        # ShutdownReq can make the scheduler exit before forward returns.
        # Retain its compiler children before they are reparented.
        descendants = _process_tree(self.processes)
        if self.client is not None and self.loop is not None and self.loop.is_running():
            if any(_alive(process) for process in self.processes):

                async def stop() -> None:
                    await self.client.forward(
                        self.backend.shutdown_request(), timeout_ms=5000
                    )

                with contextlib.suppress(Exception):
                    self.run(stop(), timeout_s=10.0)
            with contextlib.suppress(Exception):
                self.loop.call_soon_threadsafe(self.client.close)
        survivors = terminate_process_tree(
            self.processes, timeout_s, descendants=descendants
        )
        if self.loop is not None:
            with contextlib.suppress(Exception):
                self.loop.call_soon_threadsafe(self.loop.stop)
            if self.thread is not None:
                self.thread.join(timeout=10.0)
            if not self.loop.is_running():
                with contextlib.suppress(Exception):
                    self.loop.close()
        self.model_directories.close()
        return survivors


class SGLangEngine:
    """Serve world-model branches from SGLang Diffusion replicas owned by this process.

    Subclasses set :attr:`_plugin_module` and :attr:`_pipeline_name`, implement
    :meth:`_build_requests` and :meth:`_parse_outputs`, validate their own
    arguments and call ``super().__init__``; their public prediction method
    calls :meth:`_serve`.

    Args:
        model_path: A checkpoint path or a temporary directory context kept
            open until the server and its workers shut down.
        gpu: First CUDA device; replica ``r`` runs on device ``gpu + r``.
        dp_size: Independent replicas; requests are distributed round-robin.
        batching_max_size: Largest group the scheduler forms per replica.
        batching_delay_ms: How long the scheduler waits to fill a group.
        reply_timeout_s: Longest wait for any reply; a request raises
            :attr:`_timeout_error` instead of waiting forever.
        pipeline_config: The pipeline's ``pipeline_config`` dictionary.
        server_args: Extra SGLang ``ServerArgs`` keyword arguments; they cannot
            override the arguments above. Unless named here, ``master_port``
            and ``scheduler_port`` are free ports the OS picks, so engines
            started together on one host do not collide on SGLang's defaults.
        backend: Testing hook replacing :meth:`_create_backend`.

    Raises:
        ValueError: An argument is invalid.
        SGLangServingError: (:attr:`_error`) The server failed to start.
    """

    #: External-model package SGLang imports in every process.
    _plugin_module: ClassVar[str] = ""
    #: Registered SGLang pipeline name.
    _pipeline_name: ClassVar[str] = ""
    #: Exception types the engine raises.
    _error: ClassVar[type[SGLangServingError]] = SGLangServingError
    _timeout_error: ClassVar[type[SGLangServingTimeout]] = SGLangServingTimeout
    #: Name of the client event-loop thread.
    _client_thread_name: ClassVar[str] = "sglang-client"
    #: Prefix of generated request IDs.
    _request_prefix: ClassVar[str] = "sglang"

    def __init__(
        self,
        model_path: str | Path | contextlib.AbstractContextManager[Path],
        *,
        gpu: int = 0,
        dp_size: int = 1,
        batching_max_size: int = 1,
        batching_delay_ms: float = 50.0,
        reply_timeout_s: float = 1800.0,
        pipeline_config: Mapping[str, Any] | None = None,
        server_args: Mapping[str, Any] | None = None,
        backend: Any = None,
    ) -> None:
        if not self._plugin_module or not self._pipeline_name:
            raise TypeError(
                f"{type(self).__name__} must set _plugin_module and _pipeline_name"
            )
        for name, value, minimum in (
            ("gpu", gpu, 0),
            ("dp_size", dp_size, 1),
            ("batching_max_size", batching_max_size, 1),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(
                    f"{name} must be an integer >= {minimum}, got {value!r}"
                )
        delay = float(batching_delay_ms)
        if not delay >= 0:
            raise ValueError("batching_delay_ms must be non-negative")
        overrides = dict(server_args or {})
        backend = backend if backend is not None else self._create_backend()
        timeout = float(reply_timeout_s)
        if not 0 < timeout <= backend.max_timeout_s():
            raise ValueError(
                f"reply_timeout_s must be in (0, {backend.max_timeout_s()}]"
            )
        self._reply_timeout_s = timeout
        self._requests = itertools.count()
        self._session = uuid.uuid4().hex[:8]
        self._sleeping = False
        self._in_flight = 0
        self._counter_lock = threading.Lock()
        self._completed: Counter[int] = Counter()
        self.dp_size = dp_size
        self.batching_max_size = batching_max_size

        kwargs = {
            "model_path": None,
            "pipeline_class_name": self._pipeline_name,
            "backend": "sglang",
            "num_gpus": dp_size,
            "nnodes": 1,
            "node_rank": 0,
            "dp_size": dp_size,
            "base_gpu_id": gpu,
            "batching_mode": "dynamic",
            "batching_max_size": batching_max_size,
            "batching_delay_ms": delay,
            "warmup_mode": "off",
            "output_path": None,
            "pipeline_config": dict(pipeline_config or {}),
        }
        reserved = sorted(set(overrides) & set(kwargs))
        if reserved:
            raise ValueError(f"server_args cannot override {reserved}")
        kwargs.update(overrides)
        missing = [name for name in PORT_ARGUMENTS if name not in overrides]
        kwargs.update(zip(missing, free_ports(len(missing))))

        resources = EngineResources(self._client_thread_name)
        resources.backend = backend
        self._resources = resources
        self._finalizer = weakref.finalize(self, resources.close)
        try:
            if not isinstance(model_path, (str, Path)):
                model_path = resources.model_directories.enter_context(model_path)
            kwargs["model_path"] = str(model_path)
            resources.server_args = backend.build_server_args(**kwargs)
            for process in backend.launch(resources.server_args, timeout_s=timeout):
                resources.processes.append(process)
            if dp_size > 1 and len(resources.processes) != dp_size:
                raise self._error(
                    f"Expected {dp_size} ready replicas, got {len(resources.processes)}."
                )
            resources.start_loop()

            async def connect() -> Any:
                client = backend.make_client()
                try:
                    client.initialize(resources.server_args)
                except BaseException:
                    # The engine has not taken ownership of the client yet.
                    with contextlib.suppress(Exception):
                        client.close()
                    raise
                return client

            resources.client = resources.run(connect())
        except BaseException as error:
            # No connected client can ask partially started workers to exit.
            survivors = resources.close(timeout_s=0)
            if survivors:
                error.add_note(
                    f"Diffusion processes still alive after startup failure: {survivors}"
                )
            if isinstance(error, (ValueError, FileNotFoundError, SGLangServingError)):
                raise
            raise self._error(f"SGLang server failed to start: {error}") from error

    # ------------------------------------------------------------- subclass hooks
    def _create_backend(self) -> Any:
        """Return the SGLang backend (the default sets up :attr:`_plugin_module`)."""
        engine = type(self)
        backend_cls = type(
            f"{engine.__name__}Backend",
            (SGLangServerBackend,),
            {"plugin_module": engine._plugin_module, "error": engine._error},
        )
        return backend_cls()

    def _build_requests(self, *args: Any, **kwargs: Any) -> list[Any]:
        """Validate the branches and build one prepared request per branch.

        Raises:
            ValueError: A branch is invalid (nothing has been sent).
        """
        raise NotImplementedError

    def _parse_outputs(
        self, results: Sequence[Any], *args: Any, **kwargs: Any
    ) -> list[Any]:
        """Turn the scheduler replies (one per request, in order) into predictions."""
        raise NotImplementedError

    def _next_request_id(self) -> str:
        """A request ID unique to this engine."""
        return f"{self._request_prefix}-{self._session}-{next(self._requests)}"

    # ------------------------------------------------------------------ helpers
    def _check_open(self) -> None:
        if self._resources.closed:
            raise self._error("the engine has been shut down")

    def _dead_processes(self) -> list[Any]:
        return [process for process in self._resources.processes if not _alive(process)]

    def _raise_if_dead(self) -> None:
        dead = self._dead_processes()
        if dead:
            details = ", ".join(
                f"{getattr(process, 'name', process.pid)} (pid {process.pid}, "
                f"exit {getattr(process, 'exitcode', None)})"
                for process in dead
            )
            raise self._error(f"SGLang worker process(es) exited: {details}")

    def _timeout_ms(self) -> int:
        return max(1, round(self._reply_timeout_s * 1000))

    async def _forward_all(self, requests: Sequence[Any]) -> list[Any]:
        client = self._resources.client
        timeout_ms = self._timeout_ms()
        tasks = [
            asyncio.ensure_future(
                asyncio.wait_for(
                    client.forward(request, timeout_ms=timeout_ms), timeout_ms / 1000
                )
            )
            for request in requests
        ]
        pending = set(tasks)
        try:
            while pending:
                _, pending = await asyncio.wait(pending, timeout=WATCHDOG_INTERVAL_S)
                if pending:
                    self._raise_if_dead()
        finally:
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
        results = []
        for index, task in enumerate(tasks):
            error = task.exception()
            if isinstance(error, (TimeoutError, asyncio.TimeoutError)):
                self._raise_if_dead()
                raise self._timeout_error(
                    f"request {index} got no reply within {self._reply_timeout_s:g} s"
                ) from error
            if error is not None:
                raise self._error(f"request {index} failed: {error}") from error
            results.append(task.result())
        return results

    def _submit(self, requests: Sequence[Any]) -> list[Any]:
        with self._counter_lock:
            self._in_flight += len(requests)
        try:
            return self._resources.run(self._forward_all(requests))
        finally:
            with self._counter_lock:
                self._in_flight -= len(requests)

    @staticmethod
    def _output_error(result: Any) -> str | None:
        """The error message of a reply, or ``None``."""
        if isinstance(result, Mapping):
            if result.get("status") == "error":
                return str(result.get("message"))
            return None
        return getattr(result, "error", None)

    def _serve(self, *args: Any, **kwargs: Any) -> list[Any]:
        """Build, submit and parse one round of requests.

        The arguments are passed to :meth:`_build_requests` and, after the
        replies, to :meth:`_parse_outputs`.

        Raises:
            SGLangServingError: The server is asleep, shut down, failed a
                request or lost a worker.
            SGLangServingTimeout: A reply did not arrive in time.
        """
        self._check_open()
        if self._sleeping:
            raise self._error("the server is asleep; call wake() first")
        requests = self._build_requests(*args, **kwargs)
        self._raise_if_dead()
        results = self._submit(requests)
        outputs = self._parse_outputs(results, *args, **kwargs)
        # Count replies attributed by the pipeline, never inferred round-robin.
        pids = [getattr(output, "info", {}).get("worker_pid") for output in outputs]
        with self._counter_lock:
            self._completed.update(pid for pid in pids if pid is not None)
        return outputs

    # --------------------------------------------------------------------- API
    @property
    def server_args(self) -> Any:
        """The SGLang ``ServerArgs`` of the owned server."""
        return self._resources.server_args

    def _control(self, request: Any, action: str) -> Any:
        self._check_open()
        self._raise_if_dead()
        (result,) = self._submit([request])
        error = self._output_error(result)
        payload = getattr(result, "output", None)
        if (
            not error
            and isinstance(payload, Mapping)
            and payload.get("success") is False
        ):
            error = payload.get("message", "unsuccessful")
        if error:
            raise self._error(f"{action} failed: {error}")
        return payload

    def sleep(self) -> None:
        """Release GPU memory: move every replica's modules to pinned CPU memory.

        Raises:
            SGLangServingError: A replica failed to release its memory.
        """
        self._control(self._resources.backend.release_request(), "sleep")
        self._sleeping = True

    def wake(self) -> None:
        """Move every replica's modules back to its GPU.

        Raises:
            SGLangServingError: A replica failed to resume.
        """
        self._control(self._resources.backend.resume_request(), "wake")
        self._sleeping = False

    @property
    def sleeping(self) -> bool:
        """Whether :meth:`sleep` released the GPU memory."""
        return self._sleeping

    def deployment(self) -> dict[str, Any]:
        """Per-replica process, current GPU memory and actual successful replies."""
        with self._counter_lock:
            counts = self._completed.copy()
        memory = _gpu_memory_by_pid()
        args = self.server_args
        ports = getattr(args, "scheduler_ports", None)
        return {
            "master_port": args.master_port,
            "replicas": [
                {
                    "rank": rank,
                    "pid": process.pid,
                    "scheduler_port": ports[rank]
                    if ports
                    else args.scheduler_port + rank,
                    "alive": _alive(process),
                    "completed_branches": counts[process.pid],
                    "gpu_memory_bytes": memory.get(process.pid),
                }
                for rank, process in enumerate(self._resources.processes)
            ],
        }

    def health(self) -> dict[str, Any]:
        """Report process liveness and, when idle, scheduler responsiveness.

        A busy scheduler answers pings only between groups, so ``responsive``
        is ``None`` while requests are in flight.
        """
        resources = self._resources
        processes = [
            {
                "name": getattr(process, "name", None),
                "pid": getattr(process, "pid", None),
                "alive": _alive(process),
                "exitcode": getattr(process, "exitcode", None),
            }
            for process in resources.processes
        ]
        alive = bool(processes) and all(item["alive"] for item in processes)
        with self._counter_lock:
            in_flight = self._in_flight
        responsive: bool | None = None
        if resources.closed or not alive:
            responsive = False
        elif in_flight == 0:
            try:
                responsive = bool(
                    resources.run(resources.client.ping(), timeout_s=30.0)
                )
            except Exception:
                responsive = False
        return {
            "closed": resources.closed,
            "alive": alive and not resources.closed,
            "responsive": responsive,
            "sleeping": self._sleeping,
            "in_flight": in_flight,
            "processes": processes,
        }

    def shutdown(self, timeout_s: float = 30.0) -> list[int]:
        """Stop the server and every process it started, then wait for them.

        Sends SGLang's shutdown request, joins the workers, then terminates
        and finally kills the remaining process tree. Safe to call twice.

        Returns:
            PIDs still alive afterwards (normally empty).
        """
        survivors = self._resources.close(timeout_s)
        self._finalizer.detach()
        return survivors

    def __enter__(self) -> SGLangEngine:
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.shutdown()
