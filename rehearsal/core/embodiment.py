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

"""The per-embodiment contract the framework dispatches on.

An embodiment owns its offline data format, policy action space and the
validation of its recipe sections. Select a built-in by its short name or an
external subclass by setting ``env.train.embodiment_path``. The short name
identifies the embodiment in routes and saved rollouts.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar


@dataclass(frozen=True)
class TransitionLayout:
    """How one embodiment's imagined transitions are stored."""

    #: Stored cameras, by observation camera name, in stored order.
    cameras: tuple[str, ...]
    #: Stored ``(height, width)``.
    image_size: tuple[int, int]
    #: Resize each view to ``image_size``; otherwise views must already match.
    resize: bool
    #: Label recorded with the images.
    image_preprocessing: str
    #: Names of the policy-state and native world-model-state tracks.
    policy_state: str
    world_model_state: str
    #: Width of one state row in both tracks.
    state_dim: int


class Simulator(ABC):
    """One environment of a simulator evaluation, stepping one task.

    Observations use the shared format (:mod:`rehearsal.core.observation`) with a
    batch of one; ``states`` is the embodiment's native state, and the policy
    reaches its own state through :meth:`Embodiment.policy_states`.
    """

    #: Environment steps of one episode.
    horizon: int

    @abstractmethod
    def reset(
        self, *, record_path: Path | None = None, metadata: dict | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Start the next episode; return its observation and metadata.

        With ``record_path`` the simulator records the episode there, in the
        embodiment's recording format, until :meth:`finish_episode`.
        """

    @abstractmethod
    def step(
        self, actions: Any, *, max_steps: int, frame_every: int = 0
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Execute ``actions`` ``[K, A]`` one per step until success or
        ``max_steps``. Returns the observation and ``{"success", "steps",
        "frames"}``; ``frames`` holds every ``frame_every``-th rendered frame.
        """

    def finish_episode(self, *, success: bool) -> Path | None:
        """Commit a recorded episode; return its file (``None`` if not recording)."""
        return None

    @abstractmethod
    def close(self) -> None: ...


@dataclass(frozen=True)
class SceneEpisode:
    """One episode of a fixed-scene evaluation.

    Attributes:
        task: The task.
        scene: The recorded scene of ``task`` the episode starts from.
        seed: Seed of the policy's random stream for this episode.
        cost: Expected relative run time; longer episodes start first.
    """

    task: str
    scene: int
    seed: int
    cost: float = 0.0


@dataclass(frozen=True)
class ScenePlan:
    """The fixed episodes of a run's simulator evaluation.

    Attributes:
        episodes: Every episode of one evaluation, longest first.
        identity: JSON-serializable evaluation settings compared on resume.
        replan_steps: Actions executed per policy call.
        slots_per_gpu: Simulators one policy serves on its GPU.
        attempts: Times an episode is run when its simulator fails.
    """

    episodes: tuple[SceneEpisode, ...]
    identity: Mapping[str, Any]
    replan_steps: int
    slots_per_gpu: int
    attempts: int = 3


class SceneSimulator(ABC):
    """A persistent simulator slot that starts episodes in recorded scenes.

    One slot runs episodes of any task, one after another. Observations use
    the shared format with a batch of one, as :class:`Simulator`.
    """

    @abstractmethod
    def reset_scene(
        self, episode: SceneEpisode
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Start ``episode`` in its recorded scene; return the observation and
        metadata, which holds the episode's ``horizon`` (environment steps).
        Raises if the scene cannot be reproduced exactly."""

    @abstractmethod
    def step(
        self, actions: Any, *, max_steps: int
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Execute ``actions`` ``[K, A]`` until success or ``max_steps``;
        returns the observation and ``{"success", "steps"}``."""

    @abstractmethod
    def close(self) -> None: ...


class Embodiment(ABC):
    """Offline data, policy space and config validation of one embodiment."""

    #: ``env.<split>.env_type`` in a recipe.
    name: ClassVar[str]
    #: Width of one policy action.
    policy_action_dim: ClassVar[int]
    #: Name of the policy's action space.
    policy_action_space: ClassVar[str]
    #: Action spaces its policy actions convert to, by name, with row widths.
    #: A world model declares the one it is stepped in.
    action_spaces: ClassVar[Mapping[str, int]]
    #: Camera names of its observations, in order (``observation["images"]``).
    cameras: ClassVar[tuple[str, ...]]

    def validate_offline_cfg(self, cfg: Any) -> None:
        """Check the offline data section during offline-training validation."""

    @abstractmethod
    def offline_input_roots(self, cfg: Any) -> list[Path]:
        """Return every directory the selected offline data reads from."""

    @abstractmethod
    def build_context_dataset(
        self, data_cfg: Any, context_length: int, rollout_steps: int
    ) -> Any:
        """Index the offline episodes that seed imagined rollouts.

        ``context_length`` recorded observations condition the world model;
        a branch rolls out ``rollout_steps`` steps from its anchor.
        """

    def action_converter(
        self, space: str, model_cfg: Any = None
    ) -> Callable[[Any], Any]:
        """Return the pure map from policy actions ``[..., A]`` into ``space``.

        The map reads only the actions: no states and nothing carried across
        chunks, so every world model in ``space`` sees the same rows. It
        returns a CPU float32 tensor ``[..., action_spaces[space]]``.
        ``model_cfg`` is the world model's config, which names kinematic
        assets such as a URDF.
        """
        del model_cfg
        if space != self.policy_action_space:
            raise ValueError(
                f"Embodiment {self.name!r} converts no actions to {space!r}."
            )
        return _policy_actions

    def policy_states(self, cfg: Any, observation: dict[str, Any]) -> Any:
        """Map native observation states into the policy's state space.

        Images are never touched here: every model preprocesses its own.
        """
        del cfg
        return observation["states"]

    def transition_layout(self, cfg: Any) -> TransitionLayout:
        """Describe how imagined transitions of this embodiment are stored."""
        raise ValueError(f"Embodiment {self.name!r} defines no transition layout.")

    def transition_metadata(self, cfg: Any, *, chunk_idx: int) -> dict[str, Any]:
        """Per-record metadata; must include ``state_schema`` for both tracks."""
        raise ValueError(f"Embodiment {self.name!r} defines no transition layout.")

    def transition_policy_states(
        self, generated_observations: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Policy-state rows of generated frames (default: their native states)."""
        return generated_observations

    def rubric_reward_class(self) -> type:
        """The rubric reward model of this embodiment's windows (a
        :class:`rehearsal.rewards.window_rubric.WindowRubricRewardModel`)."""
        raise ValueError(
            f"Embodiment {self.name!r} has no rubric reward windows; "
            "use reward_model.type=sparse."
        )

    def validate_rubric_reward(self, cfg: Any) -> None:
        """Check the rubric protocol and rubrics against the data."""
        self.rubric_reward_class()

    def simulator_tasks(self, cfg: Any) -> list[str]:
        """The tasks a simulator evaluation of this recipe runs, in order."""
        raise ValueError(f"Embodiment {self.name!r} has no simulator.")

    def make_simulator(
        self,
        simulator_cfg: Any,
        task: str,
        *,
        render_device: int,
        log_path: Path | None,
    ) -> Simulator:
        """Start one simulator for ``task``, rendering on GPU ``render_device``.

        ``simulator_cfg`` is ``env.eval.simulator``.
        """
        raise ValueError(f"Embodiment {self.name!r} has no simulator.")

    def export_recordings(
        self, recordings: list[dict[str, Any]], root: Path, *, receipt: dict
    ) -> Path:
        """Write recorded episodes as this embodiment's offline dataset.

        Each recording is ``{"path", "task", "task_index"}`` in episode order.
        """
        raise ValueError(f"Embodiment {self.name!r} has no simulator recordings.")

    def scene_plan(self, cfg: Any) -> ScenePlan:
        """The fixed-scene evaluation of a training run (``env.eval.simulator``)."""
        raise ValueError(
            f"Embodiment {self.name!r} has no fixed-scene simulator evaluation; set "
            "runner.eval_at_start=false and runner.imagined_eval_interval=0."
        )

    def make_scene_simulator(
        self, simulator_cfg: Any, *, render_device: int, log_path: Path | None
    ) -> SceneSimulator:
        """Start one scene simulator slot rendering on physical GPU ``render_device``."""
        raise ValueError(f"Embodiment {self.name!r} has no scene simulator.")

    def evaluation_schedule(self, cfg: Any, *, num_processes: int) -> dict[str, Any]:
        """Resolve the fixed simulator episodes of one run's evaluation.

        Returns a plan with JSON-serializable settings compared on resume.
        """
        raise ValueError(
            f"Embodiment {self.name!r} has no simulator evaluation; set "
            "runner.eval_at_start=false and runner.imagined_eval_interval=0."
        )


def _policy_actions(actions: Any) -> Any:
    import torch

    return torch.as_tensor(actions).detach().cpu().float()
