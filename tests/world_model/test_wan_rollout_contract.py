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

"""Unsupported Wan paths fail before an inference module is constructed."""

from types import SimpleNamespace

import pytest
from _fakes.realworld import make_realworld_config

from rehearsal.world_models import get_world_model_backend, registered_world_models
from rehearsal.world_models.saros import WanWorldModel


# The removed ``wan_impl``/``wan_pipeline`` selectors were replaced by
# ``model_type``; legacy or unset selectors must not reach a backend.
@pytest.mark.parametrize("model_type", ["world_model_wan", "world_model_v4", ""])
def test_unknown_world_model_type_is_rejected(model_type):
    assert registered_world_models() == frozenset({"saros", "cosmos", "gigaworld"})
    with pytest.raises(
        ValueError,
        match=rf"Unsupported world model '{model_type}'; expected one of "
        r"\['cosmos', 'gigaworld', 'saros'\]",
    ):
        get_world_model_backend(model_type)


def test_runtime_cfg_without_model_type_is_rejected(tmp_path, monkeypatch):
    cfg, _ = make_realworld_config(tmp_path, monkeypatch)
    del cfg["model_type"]
    with pytest.raises(ValueError, match="Unsupported world model"):
        get_world_model_backend(str(cfg.get("model_type", "")))


@pytest.mark.parametrize("missing", ["condition_length", "target_length"])
def test_temporal_lengths_have_no_defaults(tmp_path, monkeypatch, missing):
    """The runtime cfg must carry C and P; neither defaults."""
    cfg, _ = make_realworld_config(tmp_path, monkeypatch)
    cfg.update(condition_length=5, target_length=20)
    del cfg[missing]
    with pytest.raises(KeyError, match=missing):
        WanWorldModel(
            cfg, rollout_bridge=SimpleNamespace(rollout_step=lambda **kw: None)
        )
