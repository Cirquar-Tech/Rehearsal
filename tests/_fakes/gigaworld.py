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

"""GigaWorld sidecars of fixed-base arms built from the fake Saros registries."""

import json
from dataclasses import replace


def write_gigaworld_checkpoint(
    directory,
    payload,
    embodiment,
    *,
    view_size=(192, 256),
    condition_states=5,
    prediction_frames=20,
):
    """A portable GigaWorld checkpoint's ``gigaworld_config.json`` (no weights).

    Select one embodiment from the test registry and configure its dual-arm
    renderer for views of ``view_size``.
    """
    from rehearsal.world_models.gigaworld.architecture import StateStreamConfig
    from rehearsal.world_models.gigaworld.config import (
        ControlConfig,
        GigaWorldConfig,
        ModelConfig,
        TemporalConfig,
    )
    from rehearsal.world_models.gigaworld.control import (
        ArmCamera,
        ArmMount,
        ArmsRenderSpec,
    )
    from rehearsal.world_models.saros.world_model import EmbodimentRegistry

    source = EmbodimentRegistry.from_dict(payload["embodiments"])
    chosen = source.get(source.resolve(embodiment))
    visual = replace(
        chosen.visual,
        per_view_resize=tuple(view_size),
        training_resolution_buckets=(tuple(view_size),),
    )
    registry = EmbodimentRegistry()
    registry.register(replace(chosen, visual=visual), 0)
    wrist = (0.5, 0.5, -0.5, -0.5)
    render = ArmsRenderSpec(
        height=view_size[0],
        width=view_size[1],
        cameras=(
            ArmCamera(
                "head", "rig", (0.0, -0.4, 1.3), (1.0, 0.0, 0.0, 0.0), 90.0, 75.0
            ),
            ArmCamera("left_wrist", "left", (0.0, 0.0, 0.0), wrist, 78.0, 62.0),
            ArmCamera("right_wrist", "right", (0.0, 0.0, 0.0), wrist, 78.0, 62.0),
        ),
        arms=(
            ArmMount(
                "left",
                (0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0, 0.0),
                (0, 125, 255),
                9,
                0.0,
                1.0,
            ),
            ArmMount(
                "right",
                (0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0, 0.0),
                (255, 125, 0),
                19,
                0.0,
                1.0,
            ),
        ),
    )
    config = GigaWorldConfig(
        model=ModelConfig(
            state_stream=StateStreamConfig(
                max_state_dim=registry.max_state_dim, max_embodiments=registry.capacity
            )
        ),
        temporal=TemporalConfig(
            fps=chosen.fps,
            condition_states=condition_states,
            prediction_frames=prediction_frames,
        ),
        embodiments=registry,
        controls={0: ControlConfig(tuple(visual.camera_keys), render)},
    )
    directory.mkdir(parents=True)
    config.save(directory / "gigaworld_config.json")
    return directory


def write_aloha_cosmos_checkpoint(directory, payload, **changes):
    """A converted Aloha Cosmos contract with its original training registry."""
    directory.mkdir(parents=True)
    contract = {
        "embodiment": "aloha_arx_x5",
        "views": [
            f"observation.images.{camera}"
            for camera in ("head", "left_wrist", "right_wrist")
        ],
        "height": 240,
        "width": 320,
        "chunk_length": 20,
        "action_dim": 20,
        "state_dim": 14,
        **changes,
    }
    (directory / "cosmos_wm_serving.json").write_text(json.dumps(contract))
    (directory / "cosmos_config.json").write_text(
        json.dumps({"embodiments": payload["embodiments"]})
    )
    return directory
