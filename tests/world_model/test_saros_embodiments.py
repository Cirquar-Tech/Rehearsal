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

"""Built-in and external Saros entries share validation and construction."""

from types import SimpleNamespace

import pytest
from _fakes.recipe import saros_sampling, saros_serving
from _fakes.saros import make_saros_config
from omegaconf import OmegaConf

from rehearsal.embodiments import get_embodiment, registered_embodiments
from rehearsal.world_models import world_model_backend
from rehearsal.world_models.saros.adapter import SarosAdapter, build_saros_adapter
from rehearsal.world_models.saros.backend import SarosBackend
from rehearsal.world_models.saros.embodiments import (
    SarosEmbodiment,
    registered_saros_embodiments,
    saros_embodiment,
)


class LabAdapter(SarosAdapter):
    def __init__(self, cfg, sidecar):
        self.domain = cfg["domain"]
        self.sidecar = sidecar


LAB = SarosEmbodiment(
    embodiment="lab_arm",
    domains=("base",),
    action_space="lab_actions",
    validate_embodiment=lambda cfg, selected: selected.visual,
    adapter_class=lambda: LabAdapter,
)
LAB_PATH = f"{__name__}:LAB"


def test_external_saros_entry_drives_preflight_spec_and_adapter(tmp_path):
    registered = registered_saros_embodiments()
    model, sidecar = make_saros_config(tmp_path)
    model["embodiment"] = LAB_PATH
    cfg = OmegaConf.create(
        {
            "world_model_env": {"model": model},
            "world_model": {
                "condition_length": 5,
                "target_length": 20,
                "num_images_in_input": len(model["view_metadata"]),
                "inference_micro_batch_size": 1,
            },
        }
    )
    backend = world_model_backend(cfg)
    backend.validate_offline_cfg(cfg, SimpleNamespace(name="lab_arm"))
    assert backend.spec(cfg).action_space == LAB.action_space
    runtime = backend.runtime_cfg(cfg, cfg.world_model_env.model)
    adapter = build_saros_adapter(runtime, sidecar)
    assert isinstance(adapter, LabAdapter)
    assert adapter.domain == model["domain"] and adapter.sidecar is sidecar
    assert registered_saros_embodiments() == registered


@pytest.mark.parametrize("value", [None, "", "  ", 1, []])
def test_invalid_embodiment_option_is_rejected(value):
    with pytest.raises(ValueError, match="world_model_env.model.embodiment"):
        saros_embodiment({"embodiment": value})


@pytest.mark.parametrize(
    ("reference", "message"),
    [
        ("robotwin_v1", "Unknown Saros embodiment"),
        (f"{__name__}:MISSING", "has no Saros embodiment"),
        (f"{__name__}:LabAdapter", "must refer to a SarosEmbodiment"),
    ],
)
def test_bad_saros_reference_is_rejected(reference, message):
    with pytest.raises(ValueError, match=message):
        saros_embodiment({"embodiment": reference})


@pytest.mark.parametrize("adapter", sorted(registered_saros_embodiments()))
def test_every_entry_declares_a_complete_contract(adapter):
    entry = saros_embodiment({"embodiment": adapter})
    assert issubclass(entry.adapter_class(), SarosAdapter)
    assert callable(entry.validate_embodiment)
    assert entry.domains and all(type(name) is str for name in entry.domains)


def test_every_saros_entry_serves_a_registered_embodiment():
    served = {
        saros_embodiment({"embodiment": adapter}).embodiment
        for adapter in registered_saros_embodiments()
    }
    assert served == set(registered_embodiments())
    for name in served:
        assert get_embodiment(name).name == name


@pytest.mark.parametrize(
    ("adapter", "served", "embodiment"),
    [
        ("robocasa_native_v1", "robocasa", "realworld"),
        ("aloha_realworld_v1", "realworld", "robocasa"),
        (LAB_PATH, "lab_arm", "robodojo"),
    ],
)
def test_saros_backend_rejects_an_adapter_for_another_embodiment(
    adapter, served, embodiment
):
    cfg = OmegaConf.create(
        {
            "world_model_env": {
                "model": {
                    "model_type": "saros",
                    "embodiment": adapter,
                    **saros_sampling(),
                    "serving": saros_serving(),
                }
            }
        }
    )
    backend = world_model_backend(cfg)
    assert isinstance(backend, SarosBackend)
    with pytest.raises(ValueError, match=f"serves '{served}', not '{embodiment}'"):
        backend.validate_offline_cfg(cfg, get_embodiment(embodiment))
