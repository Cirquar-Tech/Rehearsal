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

"""Offline recipes use recorded data and never request real collection."""

import pytest
from omegaconf import open_dict

from rehearsal.config import check_world_model


@pytest.mark.parametrize("batch", [1, 2, 3, 4])
def test_wan_batch_is_independent_of_reward_batch(aloha_config_factory, batch):
    cfg = aloha_config_factory()
    cfg.world_model.inference_micro_batch_size = batch
    cfg.reward_model.inference_micro_batch_size = 2
    with open_dict(cfg):
        check_world_model(cfg)
    assert cfg.world_model.inference_micro_batch_size == batch
    assert cfg.reward_model.inference_micro_batch_size == 2


def test_components_disable_real_collection_and_model_training(component_cfg):
    cfg = component_cfg
    assert "buffer" not in cfg
    assert "world_model_trainer" not in cfg
    assert "reward_model_trainer" not in cfg
