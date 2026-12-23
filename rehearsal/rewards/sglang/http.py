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

"""Score through SGLang servers' native ``/generate`` API.

The training process renders each chat with the checkpoint's own processor
and chat template (with the protocol's template arguments) and sends the text
together with the chat's images; the server's multimodal processor expands
the image placeholders. Before the first batch :func:`check_server_prompt`
requires every server's prompt tokens of one chat to equal the local
processor's. Images travel as PNG data URLs: lossless, so the server's
processor receives the prepared pixels. A micro-batch is sent concurrently
and the server batches it.

Every request decodes greedily (temperature 0). Next-token scores are the
log-probabilities SGLang returns for the requested token IDs: for a greedy
batch its sampler takes ``log_softmax`` of the unscaled logits, so two such
values differ from the raw logits by the same normalizer, and a softmax over
them equals the softmax over the raw logits.

Any failed or malformed response raises :class:`SglangRewardError`; a missing
reward is never imputed.
"""

from __future__ import annotations

import asyncio
import base64
import io
import itertools
import json
import threading
import time
import weakref
from collections.abc import Callable, Sequence
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from typing import Any

import torch

from rehearsal.rewards.protocol import message_images
from rehearsal.serving.client import Endpoint, InferenceClient, InferenceError


class SglangRewardError(RuntimeError):
    """A reward server failed; never eligible for missing-reward imputation."""


#: PNG encoding releases the GIL; a window's 40 images encode in parallel.
_ENCODERS = ThreadPoolExecutor(8, "reward-image")
#: Greedy decoding with no penalties. Temperature 0 makes SGLang decode with
#: top_k=1 and return logprobs of the unscaled logits.
GREEDY = {
    "temperature": 0.0,
    "top_p": 1.0,
    "min_p": 0.0,
    "repetition_penalty": 1.0,
    "frequency_penalty": 0.0,
    "presence_penalty": 0.0,
}
#: Finish reasons of a normally completed request.
FINISHED = ("stop", "length")


def image_data_url(image: Any) -> str:
    """One prepared image as a lossless PNG data URL."""
    buffer = io.BytesIO()
    # Still lossless; the default level 6 costs several times the encoding
    # time for little size on a local network.
    image.save(buffer, format="PNG", compress_level=1)
    data = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{data}"


def memory_tags(release_weights: bool) -> dict[str, Any]:
    """The ``/release_memory_occupation`` and ``/resume_memory_occupation`` body.

    SGLang's tags: ``kv_cache`` and ``cuda_graph`` free without copying;
    ``weights`` copies them to newly pinned CPU memory on every release.
    """
    tags = ["kv_cache", "cuda_graph"]
    return {"tags": [*tags, "weights"] if release_weights else tags}


def _empty_timing() -> dict[str, float]:
    return {"encode_time": 0.0, "server_time": 0.0, "requests": 0.0}


async def _serve(client: InferenceClient, ready: Future) -> None:
    """Own the HTTP loop for the lifetime of this synchronous scoring client."""
    stop = asyncio.Event()
    ready.set_result((asyncio.get_running_loop(), stop))
    try:
        await stop.wait()
    finally:
        await client.close()


def _stop(loop, stop, thread) -> None:
    loop.call_soon_threadsafe(stop.set)
    thread.join()


async def _timing(client: InferenceClient) -> dict[str, float]:
    return client.take_metrics()


class SglangServerClient:
    """Requests to one or more servers of the same reward model.

    ``render`` turns a chat into the prompt text (the checkpoint's chat
    template). Successive micro-batches go to the servers in turn. The
    service host alone controls residency. Executor threads submit complete
    batches to a single event loop, sharing its connections and admission budget.
    """

    def __init__(
        self,
        urls: Sequence[str],
        *,
        render: Callable[[list[dict]], str] | None,
        timeout: float,
        max_concurrency: int,
    ) -> None:
        self.urls = [url.rstrip("/") for url in urls]
        if not self.urls:
            raise ValueError("An SGLang reward client needs at least one endpoint.")
        self.render = render
        self.timeout = timeout
        self._next = itertools.cycle(self.urls)
        self._lock = threading.Lock()
        self._timing = _empty_timing()
        self._client = InferenceClient(
            [Endpoint(url) for url in self.urls],
            timeout=timeout,
            max_in_flight=max_concurrency,
        )
        ready = Future()
        thread = threading.Thread(
            target=asyncio.run,
            args=(_serve(self._client, ready),),
            name="reward-http",
            daemon=True,
        )
        thread.start()
        self._loop, stop = ready.result()
        self._shutdown = weakref.finalize(self, _stop, self._loop, stop, thread)

    def _run(self, coroutine) -> Any:
        with self._lock:
            if not self._shutdown.alive:
                coroutine.close()
                raise SglangRewardError("SGLang reward client is closed.")
            future = asyncio.run_coroutine_threadsafe(coroutine, self._loop)
        try:
            return future.result()
        except (InferenceError, TimeoutError, ValueError, CancelledError) as error:
            raise SglangRewardError(
                f"SGLang reward request failed: {type(error).__name__}: {error}"
            ) from error

    def _call(
        self,
        method: str,
        url: str,
        path: str,
        payload=None,
        *,
        timeout: float | None = None,
    ) -> None:
        """Control-plane requests never rotate to a different server."""
        if method == "GET":
            if not self._run(self._client.health(path, url=url, timeout=timeout)):
                raise SglangRewardError(f"SGLang reward server {url} is unhealthy.")
        else:
            self._run(
                self._client.submit(
                    path,
                    json.dumps(payload).encode() if payload is not None else b"",
                    content_type="application/json",
                    url=url,
                    timeout=timeout,
                    control=True,
                )
            )

    def _post(self, url: str, path: str, payload: dict | None = None) -> Any:
        return self._call("POST", url, path, payload)

    def _request(self, messages: list[dict], sampling: dict, **fields) -> dict:
        started = time.perf_counter()
        images = list(_ENCODERS.map(image_data_url, message_images(messages)))
        body = {
            "text": self.render(messages),
            "sampling_params": {**GREEDY, **sampling},
            **fields,
        }
        if images:
            body["image_data"] = images
        elapsed = time.perf_counter() - started
        with self._lock:
            self._timing["encode_time"] += elapsed
        return body

    def _batch(self, payloads: list[dict], *, url: str | None = None) -> list[dict]:
        if url is None:
            with self._lock:
                url = next(self._next)
        started = time.perf_counter()
        bodies = [
            json.dumps(body, separators=(",", ":"), allow_nan=False).encode()
            for body in payloads
        ]
        encoded = time.perf_counter()
        results = self._run(
            self._client.submit_batch(
                "/generate",
                bodies,
                content_type="application/json",
                url=url,
            )
        )
        answered = time.perf_counter()
        try:
            responses = [json.loads(result) for result in results]
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise SglangRewardError(
                "SGLang reward server returned invalid JSON."
            ) from error
        with self._lock:
            self._timing["encode_time"] += encoded - started
            self._timing["server_time"] += answered - encoded
            self._timing["decode_time"] = (
                self._timing.get("decode_time", 0.0) + time.perf_counter() - answered
            )
            self._timing["requests"] += len(payloads)
        for response in responses:
            reason = _finish_reason(response)
            if reason not in FINISHED:
                raise SglangRewardError(
                    f"SGLang reward request did not finish normally: {reason!r}."
                )
        return responses

    def consume_timing(self) -> dict[str, float]:
        """Return and reset the time spent since the last call.

        ``encode_time`` covers rendering prompts and encoding their images,
        ``server_time`` waiting for the servers' answers; ``requests`` counts
        the requests sent. Calls may run in several threads at once (the
        reward service's ``max_concurrency``); their seconds add up, so they
        can exceed the wall time.
        """
        with self._lock:
            timing, self._timing = self._timing, _empty_timing()
        # ModelExecutor adds counters across micro-batches, not percentiles.
        timing.update(
            {
                f"http/{name}": value
                for name, value in self._run(_timing(self._client)).items()
                if name not in {"p50_time", "p95_time", "p99_time"}
            }
        )
        return timing

    def next_token_logprobs(
        self, messages: list[list[dict]], token_ids: list[int]
    ) -> torch.Tensor:
        """Next-token log-probabilities of ``token_ids``: ``[batch, len(token_ids)]``."""
        payloads = [
            self._request(
                chat,
                {"max_new_tokens": 1},
                return_logprob=True,
                token_ids_logprob=list(token_ids),
                logprob_start_len=-1,
            )
            for chat in messages
        ]
        rows = []
        for response in self._batch(payloads):
            try:
                (entries,) = response["meta_info"]["output_token_ids_logprobs"][:1]
                values = {int(entry[1]): float(entry[0]) for entry in entries}
                rows.append([values[token] for token in token_ids])
            except (KeyError, TypeError, ValueError, IndexError) as error:
                raise SglangRewardError(
                    f"SGLang reward server returned no logprobs of {token_ids}: "
                    f"{error!r}"
                ) from None
        return torch.tensor(rows, dtype=torch.float32)

    def generate(
        self, messages: list[list[dict]], eos_token_ids: list[int], max_new_tokens: int
    ) -> list[dict[str, Any]]:
        """Greedy answers: ``{"token_ids", "finish_reason"}`` per chat."""
        sampling = {
            "max_new_tokens": max_new_tokens,
            "stop_token_ids": list(eos_token_ids),
            "ignore_eos": False,
            "min_new_tokens": 0,
            "skip_special_tokens": False,
        }
        rows = []
        for response in self._batch(
            [self._request(chat, sampling) for chat in messages]
        ):
            if not isinstance(response.get("output_ids"), list):
                raise SglangRewardError("SGLang reward generation returned no tokens.")
            rows.append(
                {
                    "token_ids": response["output_ids"],
                    "finish_reason": _finish_reason(response),
                }
            )
        return rows

    def verify_prompt_tokens(self, messages: list[dict], expected: list[int]) -> None:
        """Probe every endpoint with one encoded chat, outside batch rotation."""
        payload = self._request(
            messages, {"max_new_tokens": 1}, return_prompt_token_ids=True
        )
        for url in self.urls:
            (response,) = self._batch([payload], url=url)
            try:
                tokens = [int(token) for token in response["prompt_token_ids"]]
            except (KeyError, TypeError, ValueError) as error:
                raise SglangRewardError(
                    f"SGLang reward server {url} returned no prompt tokens: {error!r}"
                ) from None
            if tokens != expected:
                raise SglangRewardError(
                    f"SGLang reward server {url} tokenizes the protocol's prompt "
                    "differently from the checkpoint's processor (tokenizer or "
                    "image processing differ); no reward was computed."
                )

    def close(self) -> None:
        with self._lock:
            self._shutdown()


def _finish_reason(response: Any) -> str | None:
    try:
        return response["meta_info"]["finish_reason"]["type"]
    except (KeyError, TypeError):
        return None


def server_urls(cfg: Any) -> list[str]:
    """``reward_model.server.urls``: running servers to score with, if any."""
    urls = cfg["server"]["urls"]
    return [] if urls is None else list(urls)


def check_server_prompt(
    client: SglangServerClient, adapter: Any, prompt: Any, messages: list[dict]
) -> None:
    """Require the server to tokenize a chat as this checkpoint's processor does.

    The server expands the image placeholders with its own processor; a
    different tokenizer or image processing (for example an ignored
    ``images.processor_kwargs``) would silently change every prompt the reward
    model sees.
    """
    text = adapter.render(prompt, messages)
    images = message_images(messages)
    kwargs = adapter.engine_processor_kwargs
    local = adapter.processor(
        text=[text],
        images=images or None,
        return_tensors="pt",
        **({"images_kwargs": kwargs} if kwargs else {}),
    )["input_ids"][0].tolist()
    client.verify_prompt_tokens(messages, local)
