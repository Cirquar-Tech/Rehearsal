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

"""Named robot configurations for training, generation and evaluation.

Every recipe composes one or more overlays in Hydra's defaults list::

    - /embodiment@embodiments.realworld: aloha_realworld
    - /embodiment@embodiments.bajie: bajie

Resolve run settings once at the root and model templates in each member.
Plugins receive the combined view of the run and their own member.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

from omegaconf import MISSING, DictConfig, OmegaConf

EMBODIMENTS = "embodiments"
# Everything outside these subtrees belongs to the run. A plugin owns the
# contents of its subtree, so new model settings need no additional rules.
_MEMBER_PATHS = {
    "env",
    "offline_data",
    "reward_model",
    "actor.model",
    "world_model_env.model",
    "rollout.model",
    "rollout.context.source_args",
}
_SPLIT_PATHS = {path.rsplit(".", 1)[0] for path in _MEMBER_PATHS if "." in path} | {
    "world_model"
}

SHARED_WORLD_MODEL_KEYS = (
    "world_model_env.model.model_type",
    "world_model_env.model.precision",
    "world_model.inference_micro_batch_size",
)


def _sections(cfg: DictConfig, prefix: str = "") -> Iterator[tuple[str, bool]]:
    """Yield the paths where run and member settings separate."""
    for key in cfg:
        path = prefix + key
        if path in _SPLIT_PATHS:
            yield from _sections(cfg[key], path + ".")
        else:
            member = path in _MEMBER_PATHS or (
                prefix == "world_model." and key != "seed"
            )
            yield path, member


def _resolved_fields(cfg: DictConfig, *, member: bool) -> DictConfig:
    """Resolve selected sections while they can still refer to their source tree."""
    result = OmegaConf.create()
    for path, per_member in _sections(cfg):
        if path == EMBODIMENTS or per_member != member:
            continue
        value = OmegaConf.select(cfg, path, default=MISSING)
        if OmegaConf.is_config(value):
            value = OmegaConf.to_container(value, resolve=True)
        OmegaConf.update(result, path, value, merge=False)
    return result


def resolve_config(raw: DictConfig) -> DictConfig:
    """Freeze run values, then resolve each member against its own defaults.

    A run field can reference a top-level model default, even if every member
    overrides it. Member templates can depend on values provided only by that
    member. Keep the original Hydra recipe untouched.
    """
    defaults = deepcopy(raw)
    OmegaConf.set_struct(defaults, False)
    entries = defaults.get(EMBODIMENTS)
    if not OmegaConf.is_dict(entries) or not entries:
        raise ValueError("embodiments must map each embodiment to its sections.")
    for name, entry in entries.items():
        if not isinstance(name, str) or not name or "." in name:
            raise ValueError(f"Invalid embodiment name {name!r} for a model submodule.")
        if not OmegaConf.is_dict(entry):
            raise ValueError(f"embodiments.{name} must be a mapping.")
        invalid = sorted(path for path, member in _sections(entry) if not member)
        if invalid:
            raise ValueError(
                f"embodiments.{name} sets the run's {invalid}. Set these at the top level."
            )

    # Fix paths at the driver before resolving any expressions that use them.
    # Workers may run in a different directory, and log paths can contain a timestamp.
    for path in ("paths.data_root", "paths.model_root", "runner.logger.log_path"):
        value = OmegaConf.select(defaults, path)
        if value is not None:
            OmegaConf.update(defaults, path, str(Path(value).absolute()))

    run = _resolved_fields(defaults, member=False)
    del defaults[EMBODIMENTS]
    # Replace interpolated run settings before any member can change their inputs.
    defaults.merge_with(run)
    run.embodiments = {
        name: _resolved_fields(OmegaConf.merge(defaults, entries[name]), member=True)
        for name in sorted(entries)
    }
    OmegaConf.set_struct(run, OmegaConf.is_struct(raw))
    return run


class EmbodimentConfigs(Mapping[str, DictConfig]):
    """A run's members in the stable order used for routing and replay.

    Derive members on demand so a consumer of just the names or one shared
    setting need not copy every model configuration.
    """

    def __init__(self, cfg: DictConfig):
        self.run = cfg
        self.names = tuple(sorted(cfg.embodiments))
        self._members: dict[str, DictConfig] = {}

    def __getitem__(self, name: str) -> DictConfig:
        if name not in self._members:
            run = OmegaConf.masked_copy(
                self.run, [key for key in self.run if key != EMBODIMENTS]
            )
            OmegaConf.set_struct(run, False)
            run.merge_with(self.run.embodiments[name])
            OmegaConf.set_struct(run, OmegaConf.is_struct(self.run))
            self._members[name] = run
        return self._members[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self.names)

    def __len__(self) -> int:
        return len(self.names)

    @property
    def multiple(self) -> bool:
        return len(self) > 1

    @property
    def first(self) -> DictConfig:
        """The sole member or a representative for validated shared settings."""
        return self[self.names[0]]


def save_configs(cfg: DictConfig, directory: Path) -> None:
    """Persist the resolved run and the complete view supplied to each plugin."""
    directory.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, directory / "config.yaml")
    for name, member in EmbodimentConfigs(cfg).items():
        OmegaConf.save(member, directory / f"config.{name}.yaml")


def policy_model_cfg(robots: EmbodimentConfigs, *, rollout: bool = False) -> Any:
    """Apply the role's checkpoint before the backend combines members."""
    from rehearsal.policies import policy_backend

    configs = {}
    for name, member in robots.items():
        model = member.actor.model
        if rollout:
            model = model.copy()
            model.model_path = member.rollout.model.model_path
        configs[name] = model
    return policy_backend(robots.first).model_config(configs)


def _require_shared(robots: EmbodimentConfigs, key: str) -> None:
    values = {str(OmegaConf.select(sub, key)) for sub in robots.values()}
    if len(values) > 1:
        raise ValueError(
            f"One model serves every embodiment; {key} differs: {sorted(values)}."
        )


def validate_policy_configs(
    robots: EmbodimentConfigs, *, training: bool = True, rollout: bool = True
) -> None:
    """Check the policy paths used by this run on the driver's member views."""
    from rehearsal.policies import policy_backend

    for name, sub in robots.items():
        if sub.env.train.env_type != name:
            raise ValueError(
                f"embodiments.{name} configures the {sub.env.train.env_type!r} "
                "embodiment; an entry is named after its embodiment."
            )
        if not training:
            # Check the model that inference loads. The saved recipe stays intact.
            sub.actor.model.model_path = sub.rollout.model.model_path
    if robots.multiple:
        _require_shared(robots, "actor.model.model_type")
        policy_backend(robots.first).validate_embodiments(robots)
        if rollout:
            _require_shared(robots, "rollout.model.model_path")


def validate_run(cfg: DictConfig, *, training: bool = True) -> DictConfig:
    """Validate a resolved run against the components its entry point uses."""
    from rehearsal.embodiments import embodiment_for_cfg
    from rehearsal.offline_config import (
        validate_offline_model_based_cfg,
        validate_policy,
        validate_rollout_settings,
        validate_training_settings,
    )
    from rehearsal.rewards.config import validate_shared_reward
    from rehearsal.world_models import world_model_backend

    robots = EmbodimentConfigs(cfg)
    replay = training and bool(cfg.rollout.load_dir)
    evaluating = training and (
        cfg.runner.eval_at_start or cfg.runner.imagined_eval_interval > 0
    )
    if robots.multiple and not replay:
        if evaluating:
            raise ValueError(
                "A run over several embodiments has no simulator evaluation; set "
                "runner.eval_at_start=false and runner.imagined_eval_interval=0."
            )
        for key in SHARED_WORLD_MODEL_KEYS:
            _require_shared(robots, key)

    validate_policy_configs(robots, training=training, rollout=not replay)
    if training:
        validate_training_settings(cfg)
    if not replay:
        validate_rollout_settings(cfg)

    for name, sub in robots.items():
        try:
            if replay:
                validate_policy(sub, embodiment_for_cfg(sub), training=True)
            else:
                validate_offline_model_based_cfg(sub, training=training)
        except ValueError as error:
            raise ValueError(f"embodiments.{name}: {error}") from error

    if replay:
        return cfg
    if robots.multiple:
        world_model_backend(robots.first).validate_embodiments(robots)
        validate_shared_reward(robots)

    # Persist the normalized sections, including keys removed by plugins.
    for name, sub in robots.items():
        entry = cfg.embodiments[name]
        entry.reward_model = sub.reward_model
        if evaluating:
            entry.env.eval.simulator = sub.env.eval.simulator
    return cfg
