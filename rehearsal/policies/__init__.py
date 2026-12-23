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

"""Policy backends: ``actor.model.model_type`` -> backend.

Adding a policy family is a new package under ``rehearsal/policies/`` with a
:class:`rehearsal.core.policy.PolicyBackend` subclass, plus one entry here; a
backend outside the repository is named by its import path instead. Loaders
are deferred so that selecting one policy never imports another's
dependencies.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from typing import Any

from rehearsal.core.policy import PolicyBackend
from rehearsal.registry import resolve


def _openpi() -> type[PolicyBackend]:
    from rehearsal.policies.openpi.backend import OpenPIBackend

    return OpenPIBackend


_LOADERS: dict[str, Callable[[], type[PolicyBackend]]] = {
    "openpi": _openpi,
}


def registered_policies() -> frozenset[str]:
    return frozenset(_LOADERS)


@cache
def get_policy_backend(model_type: str) -> PolicyBackend:
    """The backend of ``model_type``: a registered name or a
    ``package.module:Backend`` import path."""
    return resolve(model_type, registry=_LOADERS, kind="policy backend")()


def policy_backend(cfg: Any) -> PolicyBackend:
    """The backend a recipe selects with ``actor.model.model_type``."""
    return get_policy_backend(str(cfg.actor.model.model_type))
