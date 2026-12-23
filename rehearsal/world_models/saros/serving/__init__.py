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

"""Serve Saros world models with SGLang Diffusion.

Importing this package does not import SGLang or Torch; each name below loads
its module on first access. :class:`SarosSGLangEngine` is the entry point: it
writes the SGLang model directory of a portable checkpoint, starts SGLang
scheduler/worker processes with the Saros pipeline plugin and serves batched
rollouts to the calling application. Saros runs on SGLang's own components
(:mod:`rehearsal.world_models.saros.serving.pipeline`).
"""

from importlib import import_module
from typing import Any

_EXPORTS = {
    "INPUT_KEY": ".contract",
    "PIPELINE_NAME": ".contract",
    "PLUGIN_MODULE": ".contract",
    "SarosBranch": ".contract",
    "SarosPrediction": ".contract",
    "SarosServingAssets": ".contract",
    "SarosServingError": ".contract",
    "SarosServingShape": ".contract",
    "SarosServingTimeout": ".contract",
    "quantize_frames": ".contract",
    "request_signature": ".contract",
    "SGLangBackend": ".engine",
    "SarosSGLangEngine": ".engine",
    "terminate_process_tree": ".engine",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Load an exported name's module on first access."""
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value
