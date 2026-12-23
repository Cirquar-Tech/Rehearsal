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

"""Algorithm settings and imports shared by the driver and training ranks."""

import random

import numpy as np
import torch
from _fakes.recipe import compose_case, named_run

from rehearsal.embodiment_config import resolve_config
from rehearsal.training.actor import trainer_spec
from rehearsal.training.functions import resolve_function
from rehearsal.training.loop import loop_options


def test_functions_share_resolved_recipe_settings():
    cfg = compose_case(
        "robodojo",
        "grpo",
        overrides=[
            "algorithm.advantage_fn=_fakes.algorithm:weighted_grpo",
            "algorithm.policy_loss_fn=_fakes.algorithm:weighted_loss",
            "+algorithm.experiment.scale=${algorithm.group_size}",
        ],
    )
    cfg = resolve_config(named_run(cfg))
    options = loop_options(cfg)
    trainer = trainer_spec(cfg, algorithm_cfg=options.algorithm)
    assert type(options.algorithm) is dict
    assert options.algorithm["experiment"] == {"scale": cfg.algorithm.group_size}
    assert trainer.loss.algorithm == options.algorithm
    assert trainer.loss.build().policy_loss_fn.__name__ == "weighted_loss"


def test_function_import_preserves_initialization_streams(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "random_import_plugin.py").write_text(
        "import random, numpy as np, torch\n"
        "draws = (random.random(), np.random.rand(), torch.rand(1))\n"
        "def loss(): pass\n"
    )
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    resolve_function("random_import_plugin:loss", kind="algorithm.policy_loss_fn")
    assert random.getstate() == python_state
    np.testing.assert_equal(np.random.get_state(), numpy_state)
    assert torch.equal(torch.random.get_rng_state(), torch_state)
