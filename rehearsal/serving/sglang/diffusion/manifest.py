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

"""The model directory an SGLang-native world-model pipeline loads from.

SGLang's component loaders read a diffusers-layout directory: a
``model_index.json`` naming each component's library and class, and one
subdirectory per component. A served world model has no such directory: its
DiT weights are a portable checkpoint and its frozen components (VAE, text
encoder, tokenizer) are shared assets. :func:`write_model_directory` writes the
small directory that connects them, without copying or converting any weight:

* generated components (the DiT's ``config.json`` whose ``_class_name`` names a
  ``ModelRegistry`` architecture, the scheduler's configuration) are written as
  files;
* existing components (a diffusers ``vae/``, ``text_encoder/``,
  ``tokenizer/``) are symbolic links to their directories;
* weight files of a generated component (the DiT's portable checkpoint) are
  symbolic links inside its directory.

SGLang treats a local model directory as complete only when every
weight-bearing component directory holds weight files, so the DiT's checkpoint
is linked into ``transformer/`` rather than given as a weights override.

Each engine owns a temporary directory for the lifetime of its workers.
Closing the engine removes the directory and links, leaving the assets intact.
This module imports neither Torch nor SGLang (engines write the directory
before starting the server).
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

#: ``_diffusers_version`` recorded in ``model_index.json`` (SGLang requires the field).
DIFFUSERS_VERSION = "0.37.0"


def default_cache_root() -> Path:
    """``$XDG_CACHE_HOME/rehearsal/sglang_diffusion`` (``~/.cache`` by default)."""
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "rehearsal" / "sglang_diffusion"


@dataclass(frozen=True)
class Component:
    """One ``model_index.json`` entry.

    Attributes:
        library: ``"diffusers"`` or ``"transformers"``.
        class_name: The component class (for the DiT, a ``ModelRegistry`` name).
        config: A generated configuration written to ``<name>/<config_file>``.
        config_file: The configuration's file name.
        files: Files linked into a generated component's directory, by name
            (for example its weights).
        source: An existing component directory linked as ``<name>``.
    """

    library: str
    class_name: str
    config: Optional[Mapping[str, Any]] = None
    config_file: str = "config.json"
    files: Mapping[str, str] = field(default_factory=dict)
    source: Optional[str] = None

    def __post_init__(self) -> None:
        if (self.config is None) == (self.source is None):
            raise ValueError(
                "a component has either a generated config or a source directory"
            )
        if self.source is not None and self.files:
            raise ValueError("a linked component directory cannot hold extra files")


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


@contextmanager
def write_model_directory(
    cache_root: str | Path,
    *,
    pipeline_class_name: str,
    components: Mapping[str, Component],
) -> Iterator[Path]:
    """Create an isolated model directory for one running engine.

    Args:
        cache_root: Parent of the temporary model directory.
        pipeline_class_name: ``model_index.json`` ``_class_name``.
        components: The components by ``model_index.json`` name.

    Yields:
        The directory (SGLang's ``model_path``).

    Raises:
        FileNotFoundError: A linked directory or file is missing.
        ValueError: ``components`` is empty or names a reserved key.
    """
    if not components:
        raise ValueError("a model directory needs at least one component")
    resolved: dict[str, Component] = {}
    for name, component in components.items():
        if not name or name.startswith("_") or name in {".", ".."} or "/" in name:
            raise ValueError(f"invalid component name {name!r}")
        if component.source is not None:
            source = Path(component.source).expanduser().resolve(strict=True)
            if not source.is_dir():
                raise FileNotFoundError(
                    f"component {name!r} source is not a directory: {source}"
                )
            component = Component(
                component.library, component.class_name, source=str(source)
            )
        else:
            if component.config_file in {"", ".", ".."} or "/" in component.config_file:
                raise ValueError(f"invalid config file name for component {name!r}")
            files = {}
            for file_name, target in component.files.items():
                if "/" in file_name or file_name == component.config_file:
                    raise ValueError(
                        f"invalid file name {file_name!r} in component {name!r}"
                    )
                path = Path(target).expanduser().resolve(strict=True)
                if not path.is_file():
                    raise FileNotFoundError(
                        f"component {name!r} file is missing: {path}"
                    )
                files[file_name] = str(path)
            component = Component(
                component.library,
                component.class_name,
                config=dict(component.config),
                config_file=component.config_file,
                files=files,
            )
        resolved[name] = component
    index = {
        "_class_name": pipeline_class_name,
        "_diffusers_version": DIFFUSERS_VERSION,
    }
    for name, component in resolved.items():
        index[name] = [component.library, component.class_name]
    parent = Path(cache_root).expanduser().resolve()
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent, prefix="model-") as temporary:
        root = Path(temporary)
        for name, component in resolved.items():
            path = root / name
            if component.source is not None:
                path.symlink_to(component.source, target_is_directory=True)
                continue
            path.mkdir()
            _write_json(path / component.config_file, component.config)
            for file_name, target in component.files.items():
                (path / file_name).symlink_to(target)
        _write_json(root / "model_index.json", index)
        yield root
