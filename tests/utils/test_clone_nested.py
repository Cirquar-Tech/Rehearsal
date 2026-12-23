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

"""``clone_nested`` is on the imagined-rollout hot path, so its cost matters.

It must return a private CPU copy that shares no storage with its input. It ran
``.detach().cpu().clone()``, which copies the bytes twice for an accelerator
tensor because ``.cpu()`` already allocates. These tests pin both the isolation
guarantee and the single-copy behavior.
"""

import copy

import pytest
import torch

from rehearsal.core.world_model_io import clone_nested


def test_cpu_tensor_is_copied_not_aliased():
    source = torch.ones(4)
    clone = clone_nested(source)

    assert clone.data_ptr() != source.data_ptr()
    clone[0] = 99.0
    assert source[0] == 1.0


def test_result_is_always_on_cpu():
    assert clone_nested(torch.ones(2)).device.type == "cpu"


def test_gradients_are_dropped():
    source = torch.ones(3, requires_grad=True)
    clone = clone_nested(source * 2)
    assert clone.requires_grad is False
    assert clone.grad_fn is None


def test_nested_structures_are_copied_throughout():
    source = {
        "images": torch.ones(2, 3),
        "history": [torch.zeros(2), {"inner": torch.ones(1)}],
        "shape": (torch.ones(2),),
        "label": "unchanged",
    }
    clone = clone_nested(source)

    assert clone["images"].data_ptr() != source["images"].data_ptr()
    assert clone["history"][0].data_ptr() != source["history"][0].data_ptr()
    assert (
        clone["history"][1]["inner"].data_ptr()
        != source["history"][1]["inner"].data_ptr()
    )
    assert clone["shape"][0].data_ptr() != source["shape"][0].data_ptr()
    assert isinstance(clone["shape"], tuple)
    assert clone["label"] == "unchanged"

    clone["images"][0, 0] = 7.0
    assert source["images"][0, 0] == 1.0


def test_non_tensor_objects_are_deep_copied():
    source = {"meta": {"nested": [1, 2, 3]}}
    clone = clone_nested(source)
    clone["meta"]["nested"].append(4)
    assert source["meta"]["nested"] == [1, 2, 3]


def test_non_contiguous_view_is_materialized_independently():
    base = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    view = base.t()
    clone = clone_nested(view)

    torch.testing.assert_close(clone, view)
    base.zero_()
    assert clone.abs().sum() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an accelerator")
def test_accelerator_tensor_makes_exactly_one_host_copy():
    source = torch.ones(8, device="cuda")
    clone = clone_nested(source)

    assert clone.device.type == "cpu"
    torch.testing.assert_close(clone, torch.ones(8))
    # Mutating the device tensor must not reach the host copy.
    source.zero_()
    torch.testing.assert_close(clone, torch.ones(8))


def test_matches_a_deepcopy_then_move_reference():
    """Behavioral equivalence with the obvious-but-slower formulation."""

    source = {"a": torch.randn(3, 2), "b": [torch.randn(2)]}
    expected = copy.deepcopy(source)
    clone = clone_nested(source)

    torch.testing.assert_close(clone["a"], expected["a"])
    torch.testing.assert_close(clone["b"][0], expected["b"][0])
