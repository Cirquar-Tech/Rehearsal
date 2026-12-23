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

"""Algorithm functions and an objective loaded directly from a recipe."""

from types import SimpleNamespace

import torch
from _fakes.recipe import algorithm_config

from rehearsal.training.advantages import groups_of, grpo
from rehearsal.training.objective import LossConfig


class CustomObjective:
    """Use the standard loss through settings that expose only build()."""

    @staticmethod
    def settings(algorithm, *, critic):
        loss = LossConfig(dict(algorithm, policy_loss_fn=None), critic)
        return SimpleNamespace(build=loss.build)


def constant(cfg, rollout_data):
    """Give each valid chunk an advantage of one."""
    rollout_data["advantages"] = rollout_data["valid"].float()
    rollout_data["metrics"]["constant/branches"] = float(len(rollout_data["samples"]))


def loss_config(*, critic: bool, **overrides) -> LossConfig:
    return LossConfig(
        algorithm_config("gae" if critic else "grpo", **overrides), critic
    )


def relative_with_values(cfg, data):
    """Center scores within each sampled group and fit the critic to raw scores."""
    scores = data["rewards"].sum(dim=1)
    centered = torch.empty_like(scores)
    groups = groups_of(data["samples"])
    for rows in groups:
        centered[rows] = scores[rows] - scores[rows].mean()
    data["advantages"] = centered[:, None] * data["valid"]
    data["returns"] = scores[:, None] * data["valid"]
    data["metrics"]["train/groups"] = len(groups)


def weighted_grpo(cfg, rollout_data):
    """Pass a user-defined coefficient to the loss alongside each advantage."""
    grpo(cfg, rollout_data)
    scale = cfg["experiment"]["scale"]
    rollout_data["extra"]["weights"] = rollout_data["valid"].float() * scale
    rollout_data["metrics"]["rollout/advantage/scale"] = scale


def weighted_loss(cfg, batch, outputs, reduce):
    weights = batch["extra"]["weights"]
    ratio = (outputs["logprobs"] - batch["old_logprobs"]).exp()
    loss = reduce(-ratio * batch["advantages"] * weights)
    return loss, {"multiplier": reduce(weights * cfg["experiment"]["scale"])}


def clipped_loss(cfg, batch, outputs, reduce):
    """Independent equivalent of the built-in policy surrogate."""
    ratio = (outputs["logprobs"] - batch["old_logprobs"]).exp()
    clipped = ratio.clamp(1 - cfg["clip_ratio_low"], 1 + cfg["clip_ratio_high"])
    adv = batch["advantages"]
    loss = -reduce(torch.minimum(adv * ratio, adv * clipped))
    return loss, {"surrogate": loss.detach()}
