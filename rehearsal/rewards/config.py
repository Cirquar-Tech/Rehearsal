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

"""Configuration boundaries for reward plugins and shared SRT services."""

from __future__ import annotations

from collections.abc import Mapping

from omegaconf import DictConfig, OmegaConf, open_dict

from rehearsal.rewards import reward_backend, reward_spec

# All protocols of one SRT group use the same model, servers and request limits.
_SRT_KEYS = ("model", "server", "inference_micro_batch_size", "max_length")
_MODEL_KEYS = {"path"}
_SERVER_KEYS = {"urls", "options", "gpus_per_server"}


def normalize_reward_model_cfg(cfg: DictConfig) -> None:
    """Delegate all scorer-specific validation to the selected backend."""
    if not OmegaConf.is_dict(cfg.reward_model):
        raise ValueError("Offline training requires a reward_model section.")
    with open_dict(cfg.reward_model):
        reward_backend(cfg).normalize(cfg)


def normalize_srt_cfg(cfg: DictConfig, *, keys: set[str]) -> None:
    """Validate the common SRT section plus the plugin's own allowed keys.

    Call from the backend's normalize hook. A local plugin needs none of these
    keys, and skips this helper entirely.
    """
    reward = cfg.reward_model
    unknown = set(reward) - {"type", *_SRT_KEYS} - keys
    if unknown:
        raise ValueError(
            f"Unknown reward_model settings for type={reward.type}: {sorted(unknown)}."
        )
    if "protocol" in keys and OmegaConf.is_missing(reward, "protocol"):
        raise ValueError(
            "Set reward_model.protocol to the protocol YAML for this checkpoint."
        )
    _normalize_model(reward)
    _normalize_server(reward)
    for key in ("inference_micro_batch_size", "max_length"):
        if type(reward[key]) is not int or reward[key] < 1:
            raise ValueError(f"reward_model.{key} must be a positive integer.")


def with_server_urls(cfg: DictConfig, urls: tuple[str, ...]) -> DictConfig:
    """The scorer's own reward section with its assigned SRT endpoints."""
    section = OmegaConf.create(OmegaConf.to_container(cfg.reward_model, resolve=True))
    section.server.urls = list(urls)
    return section


def _normalize_model(reward: DictConfig) -> None:
    model = reward.model
    if not OmegaConf.is_dict(model):
        raise ValueError(
            "reward_model.model must be a mapping with the checkpoint path."
        )
    unknown = set(model) - _MODEL_KEYS
    if unknown:
        raise ValueError(f"Unknown reward_model.model settings: {sorted(unknown)}.")
    path = model.path
    if not isinstance(path, str) or not path.strip():
        raise ValueError(
            "reward_model.model.path must name the local reward model checkpoint."
        )


def _normalize_server(reward: DictConfig) -> None:
    """``server.options`` launch the servers; ``server.urls`` name running ones.

    ``server.gpus_per_server`` is how many GPUs one launched
    server spans: its pipeline stages (``options.engine_args.pp_size``; the
    tensor-parallel size is always 1), one per rollout GPU of a group.
    """
    from rehearsal.rewards.sglang.config import sglang_options

    server = reward.server
    if not OmegaConf.is_dict(server):
        raise ValueError("reward_model.server must be a mapping.")
    unknown = set(server) - _SERVER_KEYS
    if unknown:
        raise ValueError(f"Unknown reward_model.server settings: {sorted(unknown)}.")
    options = server.options
    if not OmegaConf.is_dict(options):
        raise ValueError("reward_model.server.options must be a mapping.")
    normalized = {
        "options": sglang_options(OmegaConf.to_container(options, resolve=True))
    }
    urls = server.urls
    if urls is not None:
        if (
            not OmegaConf.is_list(urls)
            or not urls
            or not all(
                isinstance(url, str) and url.startswith(("http://", "https://"))
                for url in urls
            )
            or len({url.rstrip("/") for url in urls}) != len(urls)
        ):
            raise ValueError(
                "reward_model.server.urls must list distinct http(s) server URLs."
            )
    normalized["urls"] = None if urls is None else list(urls)
    gpus = server.gpus_per_server
    if type(gpus) is not int or gpus < 1:
        raise ValueError(
            "reward_model.server.gpus_per_server must be a positive integer."
        )
    stages = normalized["options"]["engine_args"].get("pp_size", 1)
    if urls is None and gpus != stages:
        raise ValueError(
            f"reward_model.server.gpus_per_server ({gpus}) must equal the GPUs "
            f"of one server: options.engine_args.pp_size ({stages}); the "
            "tensor-parallel size is 1."
        )
    if urls is not None and gpus != 1:
        raise ValueError(
            "reward_model.server.gpus_per_server applies to launched servers, "
            "not to the running ones in reward_model.server.urls."
        )
    normalized["gpus_per_server"] = gpus
    reward.server = normalized


def validate_shared_reward(cfgs: Mapping[str, DictConfig]) -> None:
    """One reward backend across embodiments, with compatible services.

    Local scorers can vary their own protocol settings freely. An SRT group
    shares all launch settings except the number of images in a request,
    for which it takes the maximum across protocols.
    """
    (first_name, first), *others = cfgs.items()
    expected = reward_spec(first).srt
    for name, cfg in others:
        section = cfg.reward_model
        pair = f"{first_name} and {name}"
        if section.type != first.reward_model.type:
            raise ValueError(
                f"One reward model scores every embodiment; reward_model.type differs for {pair}."
            )
        actual = reward_spec(cfg).srt
        if (expected is None) != (actual is None):
            raise ValueError(f"Reward models of {pair} disagree on whether to use SRT.")
        if expected is None:
            continue
        differ = [key for key in _SRT_KEYS if first.reward_model[key] != section[key]]
        if differ:
            raise ValueError(
                "One reward model scores every embodiment; reward_model of "
                f"{pair} differs in {differ}."
            )
        if actual.processor_kwargs != expected.processor_kwargs:
            raise ValueError(
                f"The reward protocols of {pair} prepare images "
                "with different processor arguments; one server has one."
            )
        if actual.fp32_lm_head != expected.fp32_lm_head:
            raise ValueError(f"Reward protocols of {pair} disagree on fp32_lm_head.")
