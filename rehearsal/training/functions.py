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

"""Resolve user-supplied algorithm functions once per process."""

from collections.abc import Callable
from functools import cache

import torch

from rehearsal.registry import resolve
from rehearsal.utils.seeding import isolated_seed


def resolve_function(path: str, *, kind: str) -> Callable:
    """Load a function without consuming the worker's model initialization RNG."""
    if not isinstance(path, str):
        raise ValueError(f"{kind} must be a 'package.module:function' path.")
    return _load(path, kind)


@cache
def _load(path: str, kind: str) -> Callable:
    with isolated_seed(torch.initial_seed()):
        fn = resolve(path, registry={}, kind=kind)
    if not callable(fn):
        raise ValueError(f"{kind} {path!r} is not callable.")
    return fn
