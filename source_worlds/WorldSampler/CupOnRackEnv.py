"""Gym adapters for the Newton CupOnRack task."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import gym
import numpy as np

from sim_newton_world.Env import NewtonTaskVectorEnv


DEFAULT_CONFIG_PATH = str(
    Path(__file__).resolve().with_name("Config_CupOnRack.yaml")
)


class CupOnRackVectorEnv(NewtonTaskVectorEnv):
    """Native batched environment used by diffusion-policy rollouts."""

    def __init__(
        self,
        world_seeds,
        *,
        config_path=DEFAULT_CONFIG_PATH,
        sim_steps_per_action=12,
        use_agent_cam=True,
        use_eye_in_hand=True,
        scene_overrides=None,
    ):
        super().__init__(
            config_path=config_path,
            world_seeds=world_seeds,
            sim_steps_per_action=sim_steps_per_action,
            use_agent_cam=use_agent_cam,
            use_eye_in_hand=use_eye_in_hand,
            scene_overrides=scene_overrides,
        )


class CupOnRackEnv(gym.Env):
    """Unbatched Gym facade for debugging and standard Gym consumers."""

    metadata = {"render.modes": ["rgb_array"]}

    def __init__(
        self,
        seed=42,
        *,
        config_path=DEFAULT_CONFIG_PATH,
        sim_steps_per_action=12,
        use_agent_cam=True,
        use_eye_in_hand=True,
        scene_overrides=None,
    ):
        self._seed = int(seed)
        self.vector_env = CupOnRackVectorEnv(
            [self._seed],
            config_path=config_path,
            sim_steps_per_action=sim_steps_per_action,
            use_agent_cam=use_agent_cam,
            use_eye_in_hand=use_eye_in_hand,
            scene_overrides=scene_overrides,
        )
        self.action_space = self.vector_env.single_action_space
        self.observation_space = self.vector_env.single_observation_space

    @property
    def sim(self):
        return self.vector_env.sim

    @staticmethod
    def _unbatch(observation):
        return {key: value[0].copy() for key, value in observation.items()}

    def seed(self, seed=None):
        if seed is not None:
            self._seed = int(seed)
            self.vector_env.seed([self._seed])
        return [self._seed]

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.seed(seed)
        observation = self.vector_env.reset(
            seed=[self._seed] if seed is not None else None,
            options=deepcopy(options),
        )
        # The repository currently targets Gym's four-return API.
        if isinstance(observation, tuple):
            observation = observation[0]
        return self._unbatch(observation)

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (8,):
            raise ValueError(f"action must have shape (8,), got {action.shape}")
        observation, reward, done, info = self.vector_env.step(action[None])
        return (
            self._unbatch(observation),
            float(reward[0]),
            bool(done[0]),
            dict(info[0]),
        )

    def render(self, mode="rgb_array"):
        image = self.vector_env.render(mode=mode)
        return None if image is None else image[0]

    def close(self):
        self.vector_env.close()


__all__ = ["CupOnRackEnv", "CupOnRackVectorEnv"]
