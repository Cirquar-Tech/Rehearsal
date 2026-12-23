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

"""Bundle order and local ranks, without a Ray cluster."""

import pytest

pytest.importorskip("ray")

from rehearsal.ray.actor_group import local_ranks  # noqa: E402
from rehearsal.ray.placement import Bundle  # noqa: E402


def test_bundles_sort_by_address_then_node_then_device():
    """Two allocations on one host are two Ray nodes with one address, each
    numbering its GPUs from zero: their bundles must not interleave."""
    bundles = [
        Bundle(0, "10.0.0.9", ("1",), "node-b"),
        Bundle(1, "10.0.0.10", ("0",), "node-c"),
        Bundle(2, "10.0.0.9", ("0",), "node-b"),
        Bundle(3, "10.0.0.9", ("0",), "node-a"),
        Bundle(4, "10.0.0.9", ("1",), "node-a"),
    ]
    ordered = sorted(bundles, key=Bundle.sort_key)
    assert [b.index for b in ordered] == [3, 4, 2, 0, 1]
    # 10.0.0.9 sorts before 10.0.0.10: addresses compare as numbers.
    assert [b.node_ip for b in ordered][-1] == "10.0.0.10"
    assert local_ranks(ordered) == [(0, 2), (1, 2), (0, 2), (1, 2), (0, 1)]


def test_ranks_of_one_node_count_together():
    bundles = [Bundle(i, "127.0.0.1", (), "only") for i in range(3)]
    assert local_ranks(bundles) == [(0, 3), (1, 3), (2, 3)]
