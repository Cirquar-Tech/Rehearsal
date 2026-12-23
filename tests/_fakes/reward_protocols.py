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

"""Small external reward protocols for tests. No checkpoint assets required."""

from __future__ import annotations

import atexit
import tempfile
from functools import cache
from pathlib import Path

import yaml

from rehearsal.embodiments import get_embodiment


def sparse_protocol(body: str) -> dict:
    return {
        "type": "sparse",
        "prompt": {
            "user": "Check: {instruction}",
            "images": "before_text",
            "chat_template_kwargs": {"enable_thinking": False},
        },
        "images": {
            "cameras": list(get_embodiment(body).cameras),
            "layout": "separate",
            "size": [240, 320],
        },
        "answer": {
            "format": "token_choice",
            "tokens": {"positive": "1", "negative": "0"},
            "score": "softmax",
        },
        "frames": "all",
        "aggregation": {"chunk": "max", "terminate_on_success": True},
    }


def rubric_protocol(body: str) -> dict:
    images = {"cameras": list(get_embodiment(body).cameras), "layout": "side_by_side"}
    answer = {
        "format": "vectors",
        "kinds": {"hard": [0, 1], "soft": [0, 1]},
    }
    prompt = {
        "system": "Test judge.",
        "user": "{instruction}\n{subtask}\n{rubric}\n{answer_schema}\n",
        "observation_prefix": "Frame {index}: ",
        "rubric_fields": ["items"],
    }
    if body == "robocasa":
        # Exercise processor fitting and optional labelled fields in the parser.
        images.update(
            fit="qwen_vl_utils",
            processor_kwargs={"min_pixels": 4096, "max_pixels": 524288},
        )
        prompt["generation_prompt"] = "<notes>"
        answer.update(
            prefix="<notes>",
            reasoning={
                "style": "criterion_blocks",
                "open": "<notes>",
                "close": "</notes>",
                "fields": ["View", "Note"],
                "decision": "Pair: {active}/{score}",
                "decision_optional": True,
                "not_applicable": {"field": "Note", "text": "Skip."},
            },
        )
    elif body == "unitree":
        images["size"] = [144, 192]
    else:
        images.update(size=[192, 256], cell=[256, 256], resize="bicubic")
    return {
        "type": "rubric",
        "prompt": prompt,
        "images": images,
        "window": {"observations": 40},
        "answer": answer,
        "aggregation": {
            "method": "weighted_sum",
            "weights": {"hard": 1, "soft": "soft_weight"},
        },
    }


@cache
def _directory() -> Path:
    # Some tests compose configs at collection time or pass paths to workers.
    directory = tempfile.TemporaryDirectory(prefix="rehearsal-test-protocols-")
    atexit.register(directory.cleanup)
    return Path(directory.name)


@cache
def protocol_path(body: str, kind: str) -> str:
    """One immutable external file per test process, embodiment and scorer."""
    build = {"sparse": sparse_protocol, "rubric": rubric_protocol}[kind]
    path = _directory() / f"fixture_{body}_{kind}.yaml"
    path.write_text(yaml.safe_dump(build(body)))
    return str(path)
