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

"""Rubric files and answers: strict JSON and criterion kinds.

Used by rubric protocol files (:mod:`rehearsal.rewards.rubric_spec`) and by
embodiment rubric loaders.
"""

from __future__ import annotations

import json
import math
from typing import Any

#: Keys of the final JSON of a ``vectors`` answer, in rubric order.
TARGET_KEYS = ("criterion_order", "activation_mask", "score_vector")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate rubric JSON key: {key}.")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"Non-finite rubric JSON constant: {value}.")


def strict_json(text: str) -> Any:
    """Read one JSON value without duplicate keys or non-finite constants."""
    return json.loads(
        text, object_pairs_hook=_unique_object, parse_constant=_reject_constant
    )


def criterion_kinds(
    rubric: dict[str, Any], kinds: tuple[str, ...] = ("hard", "soft")
) -> dict[str, str]:
    """Validate definitions and resolve types by membership, never ID spelling.

    Each kind's criteria are listed in ``<kind>_criteria``.
    """
    if not isinstance(rubric, dict):
        raise ValueError("A rubric must be a JSON object.")
    result: dict[str, str] = {}
    for kind in kinds:
        definitions = rubric.get(f"{kind}_criteria")
        if not isinstance(definitions, list):
            raise ValueError(f"Rubric {kind}_criteria must be an array.")
        for definition in definitions:
            if not isinstance(definition, dict):
                raise ValueError("A criterion definition must be an object.")
            key = definition.get("criterion_id")
            if not isinstance(key, str) or not key or key in result:
                raise ValueError("Rubric criterion IDs must be nonempty and unique.")
            if definition.get("kind", kind) != kind:
                raise ValueError(f"Criterion {key} has inconsistent kind.")
            result[key] = kind
    order = rubric.get("criterion_order")
    if (
        not isinstance(order, list)
        or any(not isinstance(key, str) for key in order)
        or len(set(order)) != len(order)
        or set(order) != set(result)
    ):
        raise ValueError("criterion_order must contain every criterion exactly once.")
    for definition in rubric.get("soft_criteria") or ():
        linked = definition.get("linked_hard_criterion_ids", [])
        if (
            not isinstance(linked, list)
            or any(not isinstance(key, str) for key in linked)
            or len(set(linked)) != len(linked)
            or any(result.get(key) != "hard" for key in linked)
        ):
            raise ValueError("SOFT links must contain unique existing HARD IDs.")
    return result


def validate_soft_weight(value: Any) -> float:
    """Require a finite nonnegative scalar weight, excluding boolean values."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError("rubric.soft_weight must be a finite nonnegative number.")
    weight = float(value)
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("rubric.soft_weight must be a finite nonnegative number.")
    return weight
