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

"""One Saros engine serving the embodiments of a run over several: warmup
shapes for each, a bridge per embodiment, residency once, and the checks
that the embodiments' configs fit one engine."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from _fakes.recipe import saros_sampling, saros_serving
from omegaconf import OmegaConf

from rehearsal.core.observation import CAMERA_KEY_PREFIX
from rehearsal.serving.sglang.launcher import launch
from rehearsal.world_models import get_world_model_backend
from rehearsal.world_models.saros import bridge as saros_bridge
from rehearsal.world_models.saros.serving.contract import (
    SarosBranch,
    SarosServingAssets,
    SarosServingShape,
)


class _Engine:
    def __init__(self, checkpoint: str, assets: Any, **kwargs: Any) -> None:
        self.checkpoint, self.assets, self.kwargs = checkpoint, assets, kwargs
        self.events: list[str] = []
        self.sleeping = False

    def rollout(self, request):
        raise NotImplementedError

    def health(self):
        return {"alive": True, "responsive": True}

    def shutdown(self):
        self.events.append("shutdown")
        return []

    def sleep(self) -> None:
        self.events.append("sleep")
        self.sleeping = True

    def wake(self) -> None:
        self.events.append("wake")
        self.sleeping = False


def _cfg(tmp_path: Path, domain: str, cameras: tuple[str, ...], **serving) -> dict:
    return {
        "init_checkpoint": str(tmp_path / "weights.safetensors"),
        "vae_path": str(tmp_path / "vae"),
        "text_encoder_path": str(tmp_path / "text_encoder"),
        "tokenizer_path": str(tmp_path / "tokenizer"),
        "domain": domain,
        "image_size": [2, 4],
        "view_metadata": [{"camera_key": CAMERA_KEY_PREFIX + c} for c in cameras],
        "condition_length": 5,
        "target_length": 20,
        **saros_sampling(),
        "inference_micro_batch_size": 2,
        "serving": saros_serving(**serving),
    }


@pytest.fixture
def engines(monkeypatch):
    made: list[_Engine] = []

    def factory(*args: Any, **kwargs: Any) -> _Engine:
        made.append(_Engine(*args, **kwargs))
        return made[-1]

    api = SimpleNamespace(
        SarosSGLangEngine=factory,
        SarosBranch=SarosBranch,
        SarosServingAssets=SarosServingAssets,
        SarosServingShape=SarosServingShape,
    )
    monkeypatch.setattr(saros_bridge, "_load_api", lambda: api)
    return made


def test_one_engine_compiles_every_embodiments_shape(tmp_path, engines):
    cfgs = [
        _cfg(tmp_path, "bajie", ("head", "right_wrist"), release_memory=True),
        _cfg(tmp_path, "aloha_arx_x5", ("head", "left_wrist", "right_wrist")),
    ]
    handle = launch(saros_bridge.saros_serving_spec(cfgs))
    (engine,) = engines
    assert handle.endpoint.rollout == engine.rollout
    shapes = engine.kwargs["warmup_shapes"]
    assert [shape.embodiment for shape in shapes] == ["bajie", "aloha_arx_x5"]
    assert [len(shape.views) for shape in shapes] == [2, 3]
    assert engine.kwargs["batching_max_size"] == 2
    # The first config's serving: asleep until the first rollout.
    assert engine.events == ["sleep"]
    handle.close()
    assert engine.events == ["sleep", "shutdown"]


def test_bridges_borrow_the_engine_without_controlling_its_lifecycle(
    tmp_path, engines, monkeypatch
):
    sidecar = {
        "embodiments": {
            "embodiments": [
                {
                    "id": 0,
                    "name": name,
                    "dataset": name,
                    "action": {"dim": 20},
                    "state": {"dim": 14},
                }
                for name in ("bajie", "aloha_arx_x5")
            ]
        }
    }
    monkeypatch.setattr(saros_bridge, "validate_saros_config", lambda *a, **k: sidecar)
    cfgs = {
        name: _cfg(tmp_path, name, cameras, release_memory=True)
        for name, cameras in (
            ("bajie", ("head", "right_wrist")),
            ("aloha_arx_x5", ("head", "left_wrist", "right_wrist")),
        )
    }
    backend = get_world_model_backend("saros")
    handle = launch(backend.embodiments_serving_spec(cfgs))
    (engine,) = engines
    bridges = [
        saros_bridge.SarosRolloutBridge(cfg, adapter=object(), engine=handle.endpoint)
        for cfg in cfgs.values()
    ]
    assert len(engines) == 1 and all(b.engine is handle.endpoint for b in bridges)
    assert [b.domain for b in bridges] == ["bajie", "aloha_arx_x5"]
    for bridge in bridges:
        assert bridge.reload()["module_reloaded"] == 0.0
    assert engine.events == ["sleep"]
    handle.wake()
    for bridge in bridges:
        assert bridge.offload()["module_offloaded"] == 0.0
        bridge.close()
    assert engine.events == ["sleep", "wake"]
    handle.sleep()
    handle.close()
    assert engine.events == ["sleep", "wake", "sleep", "shutdown"]


def _section(tmp_path: Path, **model: Any) -> Any:
    return OmegaConf.create(
        {
            "world_model_env": {
                "model": {**_cfg(tmp_path, "bajie", ("head",)), **model}
            },
            "world_model": {
                "condition_length": 5,
                "target_length": 20,
                "inference_micro_batch_size": 4,
            },
        }
    )


def test_the_embodiments_configs_must_fit_one_engine(tmp_path):
    backend = get_world_model_backend("saros")
    backend.validate_embodiments(
        {"bajie": _section(tmp_path), "realworld": _section(tmp_path, domain="x")}
    )
    other = _section(tmp_path, tokenizer_path=str(tmp_path / "other"))
    with pytest.raises(ValueError, match=r"differ in \['world_model_env.model.tok"):
        backend.validate_embodiments({"bajie": _section(tmp_path), "realworld": other})
    longer = _section(tmp_path)
    longer.world_model.target_length = 24
    with pytest.raises(ValueError, match=r"world_model.target_length"):
        backend.validate_embodiments({"bajie": _section(tmp_path), "realworld": longer})


def test_the_backend_builds_a_model_per_embodiment_on_one_engine(monkeypatch):
    built = {}

    class Model:
        def __init__(self, cfg, *, engine):
            built[cfg["domain"]] = engine

    monkeypatch.setattr("rehearsal.world_models.saros.model.WanWorldModel", Model)
    models = get_world_model_backend("saros").build_embodiments(
        {"bajie": {"domain": "b"}, "realworld": {"domain": "r"}}, engine="engine"
    )
    assert list(models) == ["bajie", "realworld"]
    assert built == {"b": "engine", "r": "engine"}
