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

"""Compose configs from examples/<embodiment>/<name>.yaml and shared Hydra groups.

The checkout ships robodojo/toy. Additional configs follow the same layout
and are discovered without modifying the launcher.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
CONFIGS = ROOT / "configs"
#: The Hydra override that puts the shared groups on the search path.
SEARCH_PATH = f"hydra.searchpath=[file://{CONFIGS}]"


def example_names() -> list[str]:
    """Every example's name (``robodojo/toy``), sorted."""
    return sorted(
        path.relative_to(EXAMPLES).with_suffix("").as_posix()
        for path in EXAMPLES.glob("*/*.yaml")
    )


def compose_example(name: str, overrides: Sequence[str] = ()) -> Any:
    """The composed config of an example, with Hydra overrides applied."""
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=str(EXAMPLES), version_base="1.1"):
        return compose(config_name=name, overrides=[SEARCH_PATH, *overrides])
