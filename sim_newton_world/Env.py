"""Thin batched Gym adapter for configured Newton simulations."""

from __future__ import annotations

import gc
from copy import deepcopy

import gym
from gym import spaces
import numpy as np
import warp as wp

from .src.config import load_config
from .src.task_registry import get_simulation_class


class NewtonTaskVectorEnv(gym.vector.VectorEnv):
    """Expose one multi-world Newton simulation as a Gym vector environment."""

    metadata = {"render.modes": ["rgb_array"]}

    def __init__(
        self,
        config_path,
        world_seeds,
        *,
        sim_steps_per_action=12,
        use_agent_cam=True,
        use_eye_in_hand=False,
        scene_overrides=None,
    ):
        self.config_path = config_path
        self.config = load_config(config_path)
        self.world_seeds = [int(seed) for seed in world_seeds]
        if not self.world_seeds:
            raise ValueError("world_seeds must not be empty")
        if len(set(self.world_seeds)) != len(self.world_seeds):
            raise ValueError("world_seeds must be distinct")
        self.sim_steps_per_action = int(sim_steps_per_action)
        if self.sim_steps_per_action < 1:
            raise ValueError("sim_steps_per_action must be positive")
        self.use_agent_cam = bool(use_agent_cam)
        self.use_eye_in_hand = bool(use_eye_in_hand)
        self.scene_overrides = deepcopy(scene_overrides or {})

        action_space = spaces.Box(
            low=np.full(8, -np.inf, dtype=np.float32),
            high=np.full(8, np.inf, dtype=np.float32),
            dtype=np.float32,
        )
        observation_spaces = {
            "robot0_eef_pos": spaces.Box(
                low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32
            ),
            "robot0_eef_quat": spaces.Box(
                low=-np.inf, high=np.inf, shape=(4,), dtype=np.float32
            ),
            "robot0_gripper_qpos": spaces.Box(
                low=-np.inf, high=np.inf, shape=(1,), dtype=np.float32
            ),
        }
        if self.use_agent_cam:
            observation_spaces["agentview_image"] = spaces.Box(
                low=0, high=255, shape=(224, 224, 3), dtype=np.uint8
            )
        if self.use_eye_in_hand:
            observation_spaces["robot0_eye_in_hand_image"] = spaces.Box(
                low=0, high=255, shape=(224, 224, 3), dtype=np.uint8
            )
        super().__init__(
            num_envs=len(self.world_seeds),
            observation_space=spaces.Dict(observation_spaces),
            action_space=action_space,
        )
        self.sim = None
        self._actions = None
        self._terminated = np.zeros(self.num_envs, dtype=bool)
        self._last_obs = None

    def seed(self, seeds=None):
        if seeds is None:
            return self.world_seeds
        if isinstance(seeds, int):
            seeds = [seeds + index for index in range(self.num_envs)]
        seeds = [int(seed) for seed in seeds]
        if len(seeds) != self.num_envs:
            raise ValueError(
                f"expected {self.num_envs} seeds, got {len(seeds)}"
            )
        if len(set(seeds)) != len(seeds):
            raise ValueError("world seeds must be distinct")
        self.world_seeds = seeds
        return seeds

    def reset_async(self, seed=None, options=None):
        del options
        if seed is not None:
            self.seed(seed)

    def reset_wait(self, seed=None, options=None):
        del options
        if seed is not None:
            self.seed(seed)
        self.close_extras()
        sim_config = deepcopy(self.config.get("sim_init", {}))
        sim_config["world_count"] = self.num_envs
        sim_config["world_seeds"] = self.world_seeds
        sim_config["seed"] = self.world_seeds[0]
        sim_config["verbose"] = False
        simulation_class = get_simulation_class(
            self.config.get("simulation", "Sim_PickUp")
        )
        self.sim = simulation_class(viewer=None, **sim_config)
        scene_config = deepcopy(self.config["make_scene"])
        scene_config.update(self.scene_overrides)
        self.sim.make_scene(**scene_config)
        self._terminated.fill(False)
        self._last_obs = self._collect_observations()
        return deepcopy(self._last_obs)

    def step_async(self, actions):
        self._actions = np.asarray(actions, dtype=np.float32)

    def step_wait(self):
        if self.sim is None:
            raise RuntimeError("reset() must be called before step()")
        expected_shape = (self.num_envs, 8)
        if self._actions is None or self._actions.shape != expected_shape:
            shape = None if self._actions is None else self._actions.shape
            raise ValueError(f"actions must have shape {expected_shape}, got {shape}")

        active = ~self._terminated
        self.sim.step_policy(
            self._actions,
            frame_count=self.sim_steps_per_action,
            active_mask=active,
        )
        observations = self._collect_observations()
        for key in observations:
            observations[key][~active] = self._last_obs[key][~active]

        successes = np.asarray(self.sim.get_policy_successes(), dtype=bool)
        if successes.shape != (self.num_envs,):
            raise RuntimeError(
                "get_policy_successes() must return one boolean per world"
            )
        rewards = (active & successes).astype(np.float32)
        self._terminated |= active & successes
        self._last_obs = observations
        infos = [
            {
                "success": bool(successes[index]),
                "target_pos": self._actions[index, :3].copy(),
                "target_orn": self._actions[index, 3:7].copy(),
                "gripper": float(self._actions[index, 7]),
            }
            for index in range(self.num_envs)
        ]
        return (
            deepcopy(observations),
            rewards,
            self._terminated.copy(),
            infos,
        )

    def _collect_observations(self):
        observations = self.sim.collect_observations(
            use_agent_cam=self.use_agent_cam,
            use_eye_in_hand=self.use_eye_in_hand,
            direct=False,
        )
        result = {
            key: np.stack([observation[key] for observation in observations])
            for key in observations[0]
        }
        return result

    def render(self, mode="rgb_array"):
        if mode != "rgb_array":
            raise ValueError(f"unsupported render mode {mode!r}")
        if self._last_obs is None:
            return None
        keys = [
            key
            for key in ("agentview_image", "robot0_eye_in_hand_image")
            if key in self._last_obs
        ]
        if not keys:
            return None
        if len(keys) == 1:
            return self._last_obs[keys[0]].copy()
        spacer = np.full(
            (self.num_envs, 224, 16, 3), 255, dtype=np.uint8
        )
        return np.concatenate(
            [self._last_obs[keys[0]], spacer, self._last_obs[keys[1]]],
            axis=2,
        )

    def mark_done(self, mask):
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (self.num_envs,):
            raise ValueError(
                f"done mask must have shape ({self.num_envs},), got {mask.shape}"
            )
        self._terminated |= mask

    def close_extras(self, **kwargs):
        del kwargs
        sim = self.sim
        self.sim = None
        if sim is None:
            return
        device = getattr(sim, "device", None)
        if device is not None:
            wp.synchronize_device(device)
        del sim
        gc.collect()
        if device is not None:
            wp.synchronize_device(device)
