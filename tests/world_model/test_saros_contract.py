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

"""CPU-only checks for the Saros world model's local inference startup contract."""

from __future__ import annotations

import copy
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from _fakes.realworld import make_realworld_config
from _fakes.saros import embodiment_entry, write_saros_sidecar
from omegaconf import OmegaConf

from rehearsal.world_models.saros.contract import (
    resolve_embodiment,
    validate_saros_config,
)
from rehearsal.world_models.saros.core.data.chunk_anchor_dataset import (
    chunk_anchor_geometry_contract,
    validate_chunk_anchor_geometry,
)
from rehearsal.world_models.saros.world_model.schema import ChunkAnchor

# The fixture checkpoint's trained condition/prediction bucket.
C5P20 = {"condition_length": 5, "target_length": 20}


@pytest.fixture
def contract_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[dict[str, Any], dict[str, Any]]:
    return make_realworld_config(tmp_path, monkeypatch)


def _write_sidecar(cfg: dict[str, Any], payload: dict[str, Any]) -> None:
    write_saros_sidecar(cfg, payload)


@pytest.mark.parametrize("predictions", [None, [8, 12, 16, 20, 24]])
def test_extended_sidecar_accepts_c5p20_without_rewriting_assets(
    contract_case, predictions
):
    cfg, payload = contract_case
    payload["temporal"].update(
        total_frames=[9, 13, 17, 21, 25, 29],
        condition_frames=[1, 5],
    )
    if predictions is not None:
        payload["temporal"]["prediction_frames"] = predictions
    payload["visual"]["resize_mode"] = "letterbox"
    _write_sidecar(cfg, payload)
    path = Path(cfg["saros_config_path"])
    before = path.read_bytes()
    assert validate_saros_config(cfg, **C5P20) == payload
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "predictions",
    [None, [], [8, 12], [20, 8], [20, 20], [True, 20], [20.0], [0, 20], [6, 20], "20"],
)
def test_prediction_filter_cannot_hide_or_invalidate_c5p20(contract_case, predictions):
    cfg, payload = contract_case
    payload["temporal"]["prediction_frames"] = predictions
    _write_sidecar(cfg, payload)
    with pytest.raises(ValueError, match=r"prediction_frames|C5/P20 temporal bucket"):
        validate_saros_config(cfg, **C5P20)


@pytest.mark.parametrize("predictions", [None, [8, 16]])
def test_sidecar_bucket_selects_any_condition_and_prediction_length(
    contract_case, predictions
):
    """A C5/P16 bucket accepts target_length 16; the rule is not fixed at P20."""
    cfg, payload = contract_case
    payload["temporal"].update(total_frames=[9, 13, 21], condition_frames=[1, 5])
    if predictions is not None:
        payload["temporal"]["prediction_frames"] = predictions
    _write_sidecar(cfg, payload)
    assert validate_saros_config(cfg, condition_length=5, target_length=16) == payload
    # The same sidecar has no C5/P20 (25 total frames) or C1/P16 bucket.
    with pytest.raises(ValueError, match=r"no C5/P20 temporal bucket"):
        validate_saros_config(cfg, **C5P20)
    with pytest.raises(ValueError, match=r"no C1/P16 temporal bucket"):
        validate_saros_config(cfg, condition_length=1, target_length=16)


@pytest.mark.parametrize(
    "lengths",
    [
        {"condition_length": 5, "target_length": 16},
        {"condition_length": 1, "target_length": 20},
    ],
)
def test_sidecar_without_the_configured_bucket_is_rejected(contract_case, lengths):
    cfg, payload = contract_case
    payload["temporal"].update(total_frames=[9, 13, 25], condition_frames=[5])
    payload["temporal"]["prediction_frames"] = [8, 20]
    _write_sidecar(cfg, payload)
    with pytest.raises(ValueError, match=r"temporal bucket"):
        validate_saros_config(cfg, **lengths)


@pytest.mark.parametrize(
    "lengths",
    [
        {"condition_length": 0, "target_length": 20},
        {"condition_length": 5, "target_length": -4},
        {"condition_length": 5.0, "target_length": 20},
        {"condition_length": True, "target_length": 20},
        {"condition_length": 5, "target_length": "20"},
    ],
)
def test_temporal_lengths_must_be_positive_integers(contract_case, lengths):
    cfg, _ = contract_case
    with pytest.raises(ValueError, match="must be a positive integer"):
        validate_saros_config(cfg, **lengths)


@pytest.mark.parametrize("missing", ["condition_length", "target_length"])
def test_temporal_lengths_have_no_defaults(contract_case, missing):
    cfg, _ = contract_case
    lengths = dict(C5P20)
    del lengths[missing]
    with pytest.raises(TypeError, match=missing):
        validate_saros_config(cfg, **lengths)


@pytest.mark.parametrize("mode", [None, "crop", True, 1])
def test_unknown_visual_resize_mode_fails_before_workers(contract_case, mode):
    cfg, payload = contract_case
    payload["visual"]["resize_mode"] = mode
    _write_sidecar(cfg, payload)
    with pytest.raises(ValueError, match=r"visual\.resize_mode"):
        validate_saros_config(cfg, **C5P20)


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "unknown",
        "observed_offset",
        "unknown_field",
        "legacy_conflict",
        "adapter",
        "origin",
    ],
)
def test_rejects_ambiguous_or_incompatible_command_timing(contract_case, case):
    cfg, payload = contract_case
    metadata = embodiment_entry(payload)["action"]["source"]
    contract = metadata["source_action_contract"]["target_endpoint_contract"]
    if case == "missing":
        del metadata["source_action_contract"]
    elif case == "unknown":
        contract["kind"] = "new_unknown_v2"
    elif case == "observed_offset":
        contract["observed_frame_offset"] = 1
    elif case == "unknown_field":
        contract["shift_everything"] = True
    elif case == "legacy_conflict":
        metadata["source_action_contract"] = {
            "kind": "observed_inverse_command_local_rot6d_v1",
            "commanded_frame_offset": 1,
        }
    elif case == "adapter":
        metadata["adapter"]["feature_key"] = "action"
    elif case == "origin":
        metadata["action_label_origin"] = "observed_next_proxy"
    _write_sidecar(cfg, payload)
    with pytest.raises(
        ValueError,
        match=r"source_action_contract|target_endpoint_contract|adapter|action_label_origin",
    ):
        validate_saros_config(cfg, **C5P20)


@pytest.mark.parametrize("hydra", [False, True])
def test_validates_without_loading_weights_or_mutating_config(contract_case, hydra):
    cfg, payload = contract_case
    original = copy.deepcopy(cfg)
    supplied = OmegaConf.create(cfg) if hydra else cfg
    paths_before = sorted(Path(cfg["init_checkpoint"]).parent.rglob("*"))
    result = validate_saros_config(supplied, **C5P20)
    assert result == payload
    assert cfg == original
    assert sorted(Path(cfg["init_checkpoint"]).parent.rglob("*")) == paths_before


@pytest.mark.parametrize("hydra", [False, True])
def test_accepts_selected_resolution_bucket(contract_case, hydra):
    """The chosen non-square H,W bucket is validated."""
    cfg, payload = contract_case
    assert cfg["image_size"] == [240, 320]
    supplied = OmegaConf.create(cfg) if hydra else cfg
    assert validate_saros_config(supplied, **C5P20) == payload


@pytest.mark.parametrize(
    "size",
    [
        None,
        256,
        "240,320",
        [],
        [240],
        [240, 320, 3],
        [0, 320],
        [-240, 320],
        [239, 320],
        [320, 240],
    ],
)
def test_rejects_invalid_or_unlisted_resolution(contract_case, size):
    cfg, _ = contract_case
    cfg["image_size"] = size
    with pytest.raises(ValueError, match="image_size"):
        validate_saros_config(cfg, **C5P20)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("domain", "droid", "no domain 'droid'"),
        ("domain", None, "requires world_model_env.model.domain"),
        ("domain", 16, "requires world_model_env.model.domain"),
        ("image_size", [320, 240], "image_size"),
    ],
)
def test_rejects_incompatible_runtime_options(contract_case, field, value, error):
    cfg, _ = contract_case
    cfg[field] = value
    with pytest.raises(ValueError, match=error):
        validate_saros_config(cfg, **C5P20)


@pytest.mark.parametrize("model_type", [None, "world_model_wan"])
def test_missing_or_legacy_model_type_never_selects_saros_from_a_sidecar(
    contract_case, model_type
):
    """A valid sidecar alone never selects Saros; ``model_type`` must name it."""
    from rehearsal.world_models import get_world_model_backend

    cfg, _ = contract_case
    validate_saros_config(copy.deepcopy(cfg), **C5P20)  # the sidecar is valid
    if model_type is None:
        cfg.pop("model_type")
    else:
        cfg["model_type"] = model_type
    with pytest.raises(ValueError, match="Unsupported world model"):
        get_world_model_backend(str(cfg.get("model_type", "")))


@pytest.mark.parametrize(
    ("spec", "value", "error"),
    [
        ("action", 14, "aloha action.dim"),
        ("state", 16, "aloha state.dim"),
    ],
)
def test_rejects_wrong_robot_and_native_dimensions(contract_case, spec, value, error):
    cfg, payload = contract_case
    embodiment_entry(payload)[spec]["dim"] = value
    _write_sidecar(cfg, payload)
    with pytest.raises(ValueError, match=error):
        validate_saros_config(cfg, **C5P20)


@pytest.mark.parametrize("version", [2, 4, None])
def test_other_or_missing_sidecar_version_is_rejected(contract_case, version):
    cfg, payload = contract_case
    payload["version"] = version
    _write_sidecar(cfg, payload)
    with pytest.raises(ValueError, match="Saros v1 sidecar required"):
        validate_saros_config(cfg, **C5P20)


@pytest.mark.parametrize(
    "case",
    [
        "state_encoding",
        "field_order",
        "views",
        "normalization",
        "causal",
        "temporal",
        "bucket",
        "fps",
    ],
)
def test_rejects_semantic_changes_even_with_matching_dimensions(contract_case, case):
    cfg, payload = contract_case
    embodiment = embodiment_entry(payload)
    action, state = embodiment["action"], embodiment["state"]
    errors = {
        "state_encoding": "action/state fields differ",
        "field_order": "action/state fields differ",
        "views": "view_metadata",
        "normalization": "normalization.std",
        "causal": "action_conditioner.visibility",
        "temporal": "no C5/P20 temporal bucket",
        "bucket": "training_resolution_buckets",
        "fps": "aloha fps",
    }
    if case == "state_encoding":
        state["fields"][0]["rotation"] = "rotvec"
    elif case == "field_order":
        action["fields"].reverse()
    elif case == "views":
        # The fixture shares the sidecar view list; change only the config copy.
        cfg["view_metadata"] = copy.deepcopy(cfg["view_metadata"])
        cfg["view_metadata"][0]["description"] = "Incorrect camera prompt"
    elif case == "normalization":
        state["normalization"]["std"][2] = 0
    elif case == "causal":
        payload["action_conditioner"]["visibility"] = "causal_prefix_v1"
    elif case == "temporal":
        payload["temporal"]["total_frames"].remove(25)
    elif case == "bucket":
        embodiment["visual"]["training_resolution_buckets"] = [[256, 256]]
    elif case == "fps":
        embodiment["fps"] = 25.0
    _write_sidecar(cfg, payload)
    with pytest.raises(ValueError, match=errors[case]):
        validate_saros_config(cfg, **C5P20)


@pytest.mark.parametrize(
    "field",
    [
        "init_checkpoint",
        "saros_config_path",
        "vae_path",
        "text_encoder_path",
        "tokenizer_path",
    ],
)
def test_missing_local_assets_fail_before_worker_creation(contract_case, field):
    cfg, _ = contract_case
    cfg[field] = cfg[field] + ".absent"
    with pytest.raises(FileNotFoundError, match=field):
        validate_saros_config(cfg, **C5P20)


@pytest.mark.parametrize("field", ["vae_path", "text_encoder_path"])
@pytest.mark.parametrize("case", ["pth", "missing_marker", "invalid_json"])
def test_preflight_requires_the_same_diffusers_assets_as_serving(
    contract_case, field, case
):
    cfg, _ = contract_case
    path = Path(cfg[field])
    if case == "pth":
        legacy = path.with_suffix(".pth")
        legacy.write_bytes(b"legacy")
        cfg[field] = str(legacy)
    elif case == "missing_marker":
        (path / "config.json").unlink()
    else:
        (path / "config.json").write_text("[]")
    with pytest.raises((FileNotFoundError, ValueError), match=field):
        validate_saros_config(cfg, **C5P20)


def test_preflight_components_build_a_serving_manifest(contract_case, tmp_path):
    from rehearsal.world_models.saros.serving.contract import SarosServingAssets
    from rehearsal.world_models.saros.serving.manifest import write_model_directory
    from rehearsal.world_models.saros.world_model import SarosConfig

    cfg, _ = contract_case
    payload = validate_saros_config(cfg, **C5P20)
    assets = SarosServingAssets.from_model_config(cfg)

    def manifest():
        return write_model_directory(
            cfg["init_checkpoint"],
            SarosConfig.from_dict(payload),
            assets,
            cache_root=tmp_path / "cache",
        )

    with manifest() as directory:
        for component in ("vae", "text_encoder", "tokenizer"):
            assert (directory / component).resolve() == Path(
                cfg[f"{component}_path"]
            ).resolve()
        with manifest() as second:
            assert second != directory
            assert (second / "model_index.json").is_file()
        assert not second.exists()
        assert (directory / "model_index.json").is_file()
    assert not directory.exists()
    assert Path(cfg["vae_path"]).is_dir()


def test_sidecar_must_be_adjacent_to_checkpoint(contract_case, tmp_path):
    cfg, payload = contract_case
    cfg["saros_config_path"] = str(tmp_path / "other.json")
    _write_sidecar(cfg, payload)
    with pytest.raises(ValueError, match="sibling saros_config"):
        validate_saros_config(cfg, **C5P20)


@pytest.mark.parametrize(
    "case",
    [
        "config_missing",
        "config_invalid",
        "vocabulary_missing",
        "vocabulary_empty",
        "tokenizer_json",
    ],
)
def test_local_tokenizer_requires_configuration_and_vocabulary(contract_case, case):
    cfg, _ = contract_case
    tokenizer = Path(cfg["tokenizer_path"])
    if case == "config_missing":
        (tokenizer / "tokenizer_config.json").unlink()
    elif case == "config_invalid":
        (tokenizer / "tokenizer_config.json").write_text("not JSON")
    elif case == "vocabulary_missing":
        (tokenizer / "spiece.model").unlink()
    elif case == "vocabulary_empty":
        (tokenizer / "spiece.model").write_bytes(b"")
    elif case == "tokenizer_json":
        (tokenizer / "spiece.model").unlink()
        (tokenizer / "tokenizer.json").write_text('{"model": {"type": "Unigram"}}')
        validate_saros_config(cfg, **C5P20)
        return
    with pytest.raises((ValueError, FileNotFoundError), match="tokenizer"):
        validate_saros_config(cfg, **C5P20)


def test_chunk_anchor_format_matches_preflight_and_inference(contract_case):
    cfg, payload = contract_case
    geometry = embodiment_entry(payload)["chunk_anchor"]
    assert geometry["format"] == "absolute_eef_geometry"
    assert geometry == chunk_anchor_geometry_contract(["left", "right"])
    assert validate_saros_config(cfg, **C5P20) == payload
    parsed = ChunkAnchor(geometry)
    assert validate_chunk_anchor_geometry(parsed.geometry, action_dim=20) == 2


@pytest.mark.parametrize("format_name", [None, "absolute_eef_geometry_v1", "unknown"])
def test_chunk_anchor_rejects_missing_or_wrong_format(contract_case, format_name):
    cfg, payload = contract_case
    geometry = embodiment_entry(payload)["chunk_anchor"]
    if format_name is None:
        del geometry["format"]
    else:
        geometry["format"] = format_name
    _write_sidecar(cfg, payload)
    with pytest.raises(ValueError, match=r"chunk_anchor\.format"):
        validate_saros_config(cfg, **C5P20)
    with pytest.raises(ValueError, match="geometry format"):
        ChunkAnchor(geometry)
    with pytest.raises(ValueError, match="geometry contract"):
        validate_chunk_anchor_geometry(geometry, action_dim=20)


def test_fixture_matches_the_native_saros_parser_without_model_imports(contract_case):
    """Check the fixture with the native Saros parser, without the model runtime."""
    cfg, _ = contract_case
    script = """
import json
import sys
from pathlib import Path

from rehearsal.world_models.saros.world_model.config import SarosConfig

payload = json.loads(Path(sys.argv[1]).read_text())
config = SarosConfig.from_dict(payload)
assert config.to_dict() == payload
embodiment = config.embodiment("aloha_arx_x5")
assert config.embodiments.resolve("aloha_arx_x5") == 16
assert embodiment.action.dim == 20
assert embodiment.state.dim == 14 and embodiment.state.encoded_dim == 14
assert "torch" not in sys.modules
print("native Saros sidecar accepted without model imports")
"""
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            script,
            cfg["saros_config_path"],
        ],
        cwd=Path(__file__).resolve().parents[2],
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert "native Saros sidecar accepted" in result.stdout


@pytest.mark.parametrize(
    "case",
    [
        "reference",
        "shared",
        "offset",
        "bool_offset",
        "timing",
        "adapter",
        "geometry",
        "normalization",
        "missing_geometry",
    ],
)
def test_chunk_anchor_rejects_mixed_or_ambiguous_action_contracts(contract_case, case):
    cfg, payload = contract_case
    embodiment = embodiment_entry(payload)
    metadata = embodiment["action"]["source"]
    contract = metadata["source_action_contract"]
    if case == "reference":
        contract["reference"] = "first_condition_frame"
    elif case == "shared":
        contract["history_and_future_share_reference"] = False
    elif case == "offset":
        contract["prepared_target_row_offset"] = 1
    elif case == "bool_offset":
        contract["prepared_target_row_offset"] = False
    elif case == "timing":
        contract["target_endpoint_contract"]["commanded_frame_offset"] = 0
    elif case == "adapter":
        metadata["adapter"]["feature_key"] = "action.commanded_delta_eef"
    elif case == "geometry":
        embodiment["chunk_anchor"]["historical_actions"] = "observed_next_proxy"
    elif case == "normalization":
        embodiment["chunk_anchor"]["normalization_stage"] = (
            "before_clip_reference_transform"
        )
    else:
        embodiment["chunk_anchor"] = None
    _write_sidecar(cfg, payload)
    with pytest.raises(
        ValueError, match=r"source_action_contract|adapter|chunk_anchor"
    ):
        validate_saros_config(cfg, **C5P20)


def _registry(*embodiments):
    return {
        "embodiments": {
            "embodiments": [
                {"id": i, "name": name, "dataset": dataset}
                for i, name, dataset in embodiments
            ]
        }
    }


def test_domain_resolves_by_unique_dataset_or_full_name():
    payload = _registry(
        (3, "robomind_a_3", "robomind"),
        (4, "robomind_b_4", "robomind"),
        (16, "aloha_arx_x5_commanded_eef_16", "aloha_arx_x5"),
    )
    embodiment = resolve_embodiment(payload, "aloha_arx_x5")
    assert (embodiment.id, embodiment.name, embodiment.dataset) == (
        16,
        "aloha_arx_x5_commanded_eef_16",
        "aloha_arx_x5",
    )
    assert resolve_embodiment(payload, "robomind_b_4").id == 4
    with pytest.raises(ValueError, match="several embodiments"):
        resolve_embodiment(payload, "robomind")
    with pytest.raises(ValueError, match="no domain 'droid'"):
        resolve_embodiment(payload, "droid")


def test_domain_resolves_through_robot_sources_and_prefers_active_entries():
    payload = _registry(
        (9, "robocasa_panda_omron", "robocasa_panda_omron"),
        (20, "robocasa_osc12_raw_20", "robocasa_osc12"),
        (21, "franka", "franka"),
    )
    robot, retired, franka = payload["embodiments"]["embodiments"]
    robot["sources"] = [
        {"name": "eval", "dataset": "robocasa_eval", "provenance": {}},
        {"name": "osc12", "dataset": "robocasa_osc12", "provenance": {}},
    ]
    retired.update(status="retired", superseded_by=9)
    franka["sources"] = [{"name": "droid", "dataset": "droid", "provenance": {}}]
    # A dataset merged into a robot selects the robot, not the retired entry.
    assert resolve_embodiment(payload, "robocasa_osc12").id == 9
    assert resolve_embodiment(payload, "robocasa_eval").id == 9
    assert resolve_embodiment(payload, "droid").id == 21
    # Names still select retired entries explicitly.
    assert resolve_embodiment(payload, "robocasa_osc12_raw_20").id == 20
    franka["sources"].append({"name": "eval", "dataset": "robocasa_eval"})
    with pytest.raises(ValueError, match="several embodiments"):
        resolve_embodiment(payload, "robocasa_eval")
    with pytest.raises(ValueError, match=r"no domain 'ur5'.*robocasa_eval"):
        resolve_embodiment(payload, "ur5")
    franka["sources"] = "droid"
    with pytest.raises(ValueError, match="sources must be a list"):
        resolve_embodiment(payload, "droid")
