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

"""Compose supported configurations with isolated, tiny v4 assets."""

import pytest
from _fakes.realworld import make_realworld_config, realworld_policy_assets
from _fakes.recipe import compose_case
from omegaconf import OmegaConf


@pytest.fixture
def aloha_config_factory(tmp_path, monkeypatch):
    count = 0

    def build(*, overrides=()):
        nonlocal count
        count += 1
        cfg = compose_case("aloha", overrides=overrides)
        root = tmp_path / f"cfg-{count}"
        (root / "v4").mkdir(parents=True)
        model, _ = make_realworld_config(root / "v4", monkeypatch)
        cfg.world_model_env.model = OmegaConf.merge(
            OmegaConf.to_container(cfg.world_model_env.model, resolve=True), model
        )
        cfg.offline_data.root = str(root / "recordings")
        cfg.actor.model.model_path = str(root / "policy")
        realworld_policy_assets(root / "policy")
        return cfg

    return build


# The framework surface is independent of the number of public examples.
_MULTI_WM = ("saros", "cosmos", "gigaworld")
BACKENDS = {
    "aloha": _MULTI_WM,
    "bajie": ("saros",),
    "robocasa": _MULTI_WM,
    "robodojo": _MULTI_WM,
    "unitree": ("saros", "cosmos"),
}


@pytest.fixture(
    scope="session",
    params=[
        pytest.param((body, algorithm, wm), id=f"{body}-{algorithm}-{wm}")
        for body, backends in BACKENDS.items()
        for wm in backends
        for algorithm in ("ppo", "grpo", "sequence_advantage")
    ],
)
def component_cfg(request):
    """Shared read-only configuration for the cross-component checks."""
    cfg = compose_case(*request.param)
    OmegaConf.set_readonly(cfg, True)
    return cfg
