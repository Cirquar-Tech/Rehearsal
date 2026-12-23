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

"""A local stand-in for SGLang's native HTTP server, for reward clients.

It answers the endpoints the reward client uses and records every request:

- ``/generate`` with ``return_prompt_token_ids``: ``prompt_tokens``;
- ``/generate`` with ``token_ids_logprob``: one entry per requested token,
  its value ``token / 10 + images in the request``;
- ``/generate`` otherwise: ``generation`` token IDs, finishing with
  ``finish_reason``;
- ``/release_memory_occupation`` and ``/resume_memory_occupation``: empty
  answers that change ``released``; like SGLang, releasing twice or resuming
  memory that was not released fails;
- ``GET /health_generate``: an empty answer.

``status`` makes every request fail with that HTTP status.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit


class FakeSglangServer:
    def __init__(self) -> None:
        self.requests: list[tuple[str, dict | None]] = []
        self.generation = [5, 6, 7]
        self.finish_reason = "stop"
        self.prompt_tokens = [1, 2, 3]
        self.status = 200
        self.released = False
        #: Tags of each release/resume request, in order.
        self.memory_tags: list[list[str] | None] = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                server.requests.append((self.path, None))
                self._send(server.status, None)

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length)) if length else None
                path = urlsplit(self.path).path
                server.requests.append((self.path, body))
                if server.status != 200:
                    self._send(server.status, {"error": "failed"})
                elif path == "/generate":
                    self._send(200, server.generate(body))
                elif path in (
                    "/release_memory_occupation",
                    "/resume_memory_occupation",
                ):
                    release = path == "/release_memory_occupation"
                    server.memory_tags.append((body or {}).get("tags"))
                    if server.released == release:
                        self._send(400, {"error": "memory state"})
                    else:
                        server.released = release
                        self._send(200, None)
                else:
                    self._send(404, {"error": "unknown"})

            def _send(self, status, payload):
                data = b"" if payload is None else json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self._http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._http.server_port}"
        self._thread = threading.Thread(target=self._http.serve_forever, daemon=True)
        self._thread.start()

    def generate(self, body: dict) -> dict:
        meta = {"finish_reason": {"type": self.finish_reason}}
        if body.get("return_prompt_token_ids"):
            return {"prompt_token_ids": self.prompt_tokens, "meta_info": meta}
        tokens = body.get("token_ids_logprob")
        if tokens:
            count = len(body.get("image_data") or [])
            meta["output_token_ids_logprobs"] = [
                [[token / 10 + count, token, None] for token in reversed(tokens)]
            ]
            return {"output_ids": [tokens[0]], "meta_info": meta}
        return {"output_ids": self.generation, "meta_info": meta}

    def paths(self) -> list[str]:
        return [path for path, _ in self.requests]

    def close(self) -> None:
        self._http.shutdown()
        self._http.server_close()
