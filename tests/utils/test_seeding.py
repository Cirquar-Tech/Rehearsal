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

"""Repeatable process and request seeds, including failing model construction."""

import random
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from rehearsal.utils.seeding import derive_seed, isolated_seed, seed_process


def test_seed_derivation_is_stable_and_mixes_every_part_into_cpu_bits():
    seed = derive_seed("noise", 13579, 2)
    assert seed == 1971370927428278759
    seeds = (
        seed,
        derive_seed("sde", 13579, 2),
        derive_seed("noise", 1234, 2),
        derive_seed("noise", 13579, 3),
    )
    assert len({s & 0xFFFFFFFF for s in seeds}) == len(seeds)


def test_nested_seed_restores_all_streams_on_failure():
    def draw():
        return random.random(), np.random.random(), torch.rand(()).item()

    with isolated_seed(73):
        expected_first, expected_second = draw(), draw()
        seed_process(73)
        assert draw() == expected_first
        with pytest.raises(RuntimeError, match="construction"):
            with isolated_seed(derive_seed("test", 73)):
                assert draw() != expected_first
                raise RuntimeError("construction failed")
        assert draw() == expected_second


@pytest.mark.parametrize("initialized", [False, True])
def test_isolated_seed_touches_only_the_bound_device(monkeypatch, initialized):
    # Observe CUDA calls without needing a GPU or letting CPU setup start CUDA.
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: initialized)
    monkeypatch.setattr(torch.cuda, "current_device", Mock(return_value=2))
    for name in ("manual_seed", "manual_seed_all", "get_rng_state", "set_rng_state"):
        monkeypatch.setattr(torch.cuda, name, Mock())
    with isolated_seed(73):
        assert random.random() == random.Random(73).random()
        assert np.random.random() == np.random.RandomState(73).random()
        assert torch.initial_seed() == 73
    torch.cuda.manual_seed_all.assert_not_called()
    if initialized:
        torch.cuda.manual_seed.assert_called_once_with(73)
        torch.cuda.get_rng_state.assert_called_once_with(2)
        torch.cuda.set_rng_state.assert_called_once_with(
            torch.cuda.get_rng_state.return_value, 2
        )
    else:
        torch.cuda.current_device.assert_not_called()
        torch.cuda.manual_seed.assert_not_called()
        torch.cuda.get_rng_state.assert_not_called()
        torch.cuda.set_rng_state.assert_not_called()
