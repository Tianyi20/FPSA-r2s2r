"""Shared observation conversion and reporting for FPSA image rollouts."""

from __future__ import annotations

import collections

import numpy as np
import tqdm
import wandb

from diffusion_policy.env_runner.base_image_runner import BaseImageRunner


class FPSARolloutRunner(BaseImageRunner):
    image_keys = ("agentview_image", "robot0_eye_in_hand_image")

    def __init__(
        self,
        output_dir,
        *,
        max_steps,
        n_obs_steps,
        n_action_steps,
        train_start_seed,
        test_start_seed,
        n_train,
        n_train_vis,
        n_test,
        n_test_vis,
        fps,
        crf,
        tqdm_interval_sec,
    ):
        super().__init__(output_dir)
        self.env = None
        self.env_seeds = []
        self.env_prefixs = []
        self.env_render_enabled = []
        self.fps = int(fps)
        self.crf = int(crf)
        self.n_obs_steps = int(n_obs_steps)
        self.n_action_steps = int(n_action_steps)
        self.max_steps = int(max_steps)
        self.tqdm_interval_sec = float(tqdm_interval_sec)

        for prefix, count, n_vis, start_seed in (
            ("train/", n_train, n_train_vis, train_start_seed),
            ("test/", n_test, n_test_vis, test_start_seed),
        ):
            for index in range(count):
                self.env_seeds.append(int(start_seed) + index)
                self.env_prefixs.append(prefix)
                self.env_render_enabled.append(index < n_vis)

    def _prepare_obs(self, obs):
        result = dict(obs)
        for key in self.image_keys:
            if key in result:
                result[key] = (
                    np.moveaxis(result[key], -1, -3).astype(np.float32) / 255.0
                )
        for key in (
            "robot0_eef_pos",
            "robot0_eef_quat",
            "robot0_gripper_qpos",
        ):
            if key in result:
                result[key] = result[key].astype(np.float32)
        return result

    def _prepare_action(self, action):
        return action

    def _summarize_rollout(self, all_rewards, all_video_paths):
        max_rewards = collections.defaultdict(list)
        log_data = {}
        for seed, prefix, rewards, video_path in zip(
            self.env_seeds,
            self.env_prefixs,
            all_rewards,
            all_video_paths,
        ):
            max_reward = float(np.max(rewards))
            max_rewards[prefix].append(max_reward)
            log_data[prefix + f"sim_max_reward_{seed}"] = max_reward
            if video_path is not None:
                log_data[prefix + f"sim_video_{seed}"] = wandb.Video(
                    video_path, format="mp4"
                )

        summary = []
        total_successes = 0
        total_episodes = 0
        for prefix, values in max_rewards.items():
            mean_score = float(np.mean(values))
            log_data[prefix + "mean_score"] = mean_score
            clean_prefix = prefix.rstrip("/").replace("/", "_")
            log_data[clean_prefix + "_mean_score"] = mean_score
            successes = int(np.count_nonzero(np.asarray(values) > 0))
            episodes = len(values)
            log_data[prefix + "success_rate"] = successes / episodes
            summary.append(
                f"{clean_prefix}: {successes}/{episodes} "
                f"({successes / episodes:.1%})"
            )
            total_successes += successes
            total_episodes += episodes
        log_data["eval/success_count"] = total_successes
        log_data["eval/episode_count"] = total_episodes
        if total_episodes:
            success_rate = total_successes / total_episodes
            log_data["eval/success_rate"] = success_rate
            summary.append(
                f"overall: {total_successes}/{total_episodes} "
                f"({success_rate:.1%})"
            )
            tqdm.tqdm.write(
                f"[Rollout {type(self).__name__}] " + " | ".join(summary)
            )
        return log_data
