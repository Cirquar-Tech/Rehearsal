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

import pytest

from rehearsal.registry import resolve
from rehearsal.training.losses import huber, policy_terms

REGISTRY = {"huber": lambda: huber}


def test_registered_names_load_lazily_and_paths_import():
    assert resolve("huber", registry=REGISTRY, kind="loss") is huber
    assert (
        resolve("rehearsal.training.losses:policy_terms", registry={}, kind="loss")
        is policy_terms
    )
    assert (
        resolve(
            "rehearsal.training.losses:PolicyTerms.metrics", registry={}, kind="loss"
        )
        is not None
    )


@pytest.mark.parametrize(
    "value, message",
    [
        ("nope", "Unknown loss 'nope'"),
        ("rehearsal.training.losses:", "must be"),
        ("rehearsal.no_such_module:x", "Cannot import"),
        ("rehearsal.training.losses:missing", "has no loss"),
    ],
)
def test_unknown_names_and_bad_paths_are_rejected(value, message):
    with pytest.raises(ValueError, match=message):
        resolve(value, registry=REGISTRY, kind="loss")
