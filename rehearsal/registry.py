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

"""One way to name a pluggable component: a registered name or an import path.

Built-in components register lazy loaders under short names (``saros``,
``openpi``, ``gae``...). Anything else is named by an import path
``package.module:attribute``, so a recipe can plug in out-of-tree code (a
rollout function, a loss, an embodiment) without a framework change.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from typing import Any


def resolve(value: str, *, registry: Mapping[str, Callable[[], Any]], kind: str) -> Any:
    """Return the registered component ``value``, or import it.

    Args:
        value: A name in ``registry`` or ``package.module:attribute``
            (the attribute may be dotted).
        registry: Name to zero-argument loader.
        kind: What is being resolved, for error messages.

    Raises:
        ValueError: The name is unknown or the path does not resolve.
    """
    if ":" in value:
        module_name, _, attribute = value.partition(":")
        if not module_name or not attribute:
            raise ValueError(
                f"{kind} path {value!r} must be 'package.module:attribute'."
            )
        try:
            target: Any = importlib.import_module(module_name)
        except ImportError as error:
            raise ValueError(
                f"Cannot import the {kind} module {module_name!r}."
            ) from error
        for part in attribute.split("."):
            if not hasattr(target, part):
                raise ValueError(f"{module_name!r} has no {kind} {attribute!r}.")
            target = getattr(target, part)
        return target
    if value not in registry:
        raise ValueError(
            f"Unknown {kind} {value!r}; expected one of {sorted(registry)} "
            "or an import path 'package.module:attribute'."
        )
    return registry[value]()
