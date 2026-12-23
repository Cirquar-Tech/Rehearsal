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

"""World-model and policy specs are checked against each other and the embodiment."""

import dataclasses
from types import SimpleNamespace

import pytest

from rehearsal.core.specs import PolicySpec, WorldModelSpec, check_specs

EMBODIMENT = SimpleNamespace(
    name="toy",
    policy_action_dim=7,
    action_spaces={"joint7": 7, "eef_world8": 8},
    cameras=("front", "wrist", "side"),
)
WORLD_MODEL = WorldModelSpec(
    condition_length=1,
    chunk_length=16,
    action_space="eef_world8",
    cameras=("front", "wrist"),
)
POLICY = PolicySpec(
    chunk_length=16, action_dim=7, cameras=("front", "wrist"), has_value_head=False
)


def test_matching_specs_pass():
    check_specs(WORLD_MODEL, POLICY, EMBODIMENT)


@pytest.mark.parametrize(
    ("world_model", "policy", "match"),
    [
        (WORLD_MODEL, dataclasses.replace(POLICY, chunk_length=8), "8-action chunks"),
        (WORLD_MODEL, dataclasses.replace(POLICY, action_dim=14), "14-wide actions"),
        (
            dataclasses.replace(WORLD_MODEL, action_space="droid"),
            POLICY,
            r"stepped in 'droid' actions; toy converts .*\['eef_world8', 'joint7'\]",
        ),
        (
            dataclasses.replace(WORLD_MODEL, cameras=("top",)),
            POLICY,
            r"world model reads cameras \['top'\]",
        ),
        (
            WORLD_MODEL,
            dataclasses.replace(POLICY, cameras=("front", "top")),
            r"policy reads cameras \['top'\]",
        ),
        (
            dataclasses.replace(WORLD_MODEL, cameras=("front",)),
            POLICY,
            r"cameras \['wrist'\] the world model does not generate",
        ),
        (
            dataclasses.replace(WORLD_MODEL, predicts_states=False),
            POLICY,
            "reads proprioceptive states but the world model does not predict",
        ),
    ],
)
def test_mismatched_specs_name_the_conflict(world_model, policy, match):
    with pytest.raises(ValueError, match=match):
        check_specs(world_model, policy, EMBODIMENT)


def test_a_policy_without_proprioception_fits_a_world_model_without_states():
    check_specs(
        dataclasses.replace(WORLD_MODEL, predicts_states=False),
        dataclasses.replace(POLICY, reads_states=False),
        EMBODIMENT,
    )
