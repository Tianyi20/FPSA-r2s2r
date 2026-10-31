"""Multi-step history and action-horizon wrapper for native vector envs."""

from __future__ import annotations

from collections import deque

import gym
import numpy as np


class BatchedMultiStepWrapper(gym.vector.VectorEnvWrapper):
    def __init__(
        self,
        env,
        *,
        n_obs_steps,
        n_action_steps,
        max_episode_steps=None,
        step_callback=None,
    ):
        super().__init__(env)
        self.n_obs_steps = int(n_obs_steps)
        self.n_action_steps = int(n_action_steps)
        self.max_episode_steps = (
            None if max_episode_steps is None else int(max_episode_steps)
        )
        if self.n_obs_steps < 1 or self.n_action_steps < 1:
            raise ValueError("n_obs_steps and n_action_steps must be positive")
        self.step_callback = step_callback
        self._actions = None
        self._obs = deque(maxlen=self.n_obs_steps)
        self.reward = [[] for _ in range(self.num_envs)]
        self.done = np.zeros(self.num_envs, dtype=bool)
        self.step_count = np.zeros(self.num_envs, dtype=np.int64)

    def reset_async(self, **kwargs):
        return self.env.reset_async(**kwargs)

    def reset_wait(self, **kwargs):
        observation = self.env.reset_wait(**kwargs)
        self._obs = deque([observation], maxlen=self.n_obs_steps)
        self.reward = [[] for _ in range(self.num_envs)]
        self.done.fill(False)
        self.step_count.fill(0)
        return self._stack_observations()

    def step_async(self, actions):
        self._actions = np.asarray(actions)

    def step_wait(self):
        expected = (self.num_envs, self.n_action_steps)
        if self._actions is None or self._actions.shape[:2] != expected:
            shape = None if self._actions is None else self._actions.shape
            raise ValueError(
                f"actions must start with shape {expected}, got {shape}"
            )
        infos = [{} for _ in range(self.num_envs)]
        for action_index in range(self.n_action_steps):
            active = ~self.done
            if not np.any(active):
                break
            observation, reward, terminated, infos = self.env.step(
                self._actions[:, action_index]
            )
            self._obs.append(observation)
            self.step_count[active] += 1
            for world_id in np.flatnonzero(active):
                self.reward[world_id].append(float(reward[world_id]))

            truncated = np.zeros(self.num_envs, dtype=bool)
            if self.max_episode_steps is not None:
                truncated = active & (
                    self.step_count >= self.max_episode_steps
                )
            newly_done = active & (np.asarray(terminated, dtype=bool) | truncated)
            self.done |= newly_done
            if np.any(truncated):
                self.env.mark_done(truncated)
                for world_id in np.flatnonzero(truncated):
                    infos[world_id]["TimeLimit.truncated"] = True
            if self.step_callback is not None:
                self.step_callback(observation, active, self.step_count.copy())

        aggregate_reward = np.asarray(
            [max(values, default=0.0) for values in self.reward],
            dtype=np.float32,
        )
        return (
            self._stack_observations(),
            aggregate_reward,
            self.done.copy(),
            infos,
        )

    def _stack_observations(self):
        frames = list(self._obs)
        frames = [frames[0]] * (self.n_obs_steps - len(frames)) + frames
        return {
            key: np.stack([frame[key] for frame in frames], axis=1)
            for key in frames[-1]
        }

    def get_rewards(self):
        return [list(values) for values in self.reward]

