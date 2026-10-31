"""FPSA rollouts backed by Newton's native parallel worlds."""

from __future__ import annotations

import pathlib

import numpy as np
import torch
import tqdm

from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.env_runner.fpsa_rollout_runner import FPSARolloutRunner
from diffusion_policy.gym_util.batched_multistep_wrapper import (
    BatchedMultiStepWrapper,
)
from diffusion_policy.real_world.video_recorder import VideoRecorder
from sim_newton_world.Env import NewtonTaskVectorEnv


class NewtonImageRunner(FPSARolloutRunner):
    def __init__(
        self,
        output_dir,
        *,
        config_path,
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
        use_agent_cam=True,
        use_eye_in_hand=False,
        sim_steps_per_action=12,
        scene_overrides=None,
    ):
        super().__init__(
            output_dir,
            max_steps=max_steps,
            n_obs_steps=n_obs_steps,
            n_action_steps=n_action_steps,
            train_start_seed=train_start_seed,
            test_start_seed=test_start_seed,
            n_train=n_train,
            n_train_vis=n_train_vis,
            n_test=n_test,
            n_test_vis=n_test_vis,
            fps=fps,
            crf=crf,
            tqdm_interval_sec=tqdm_interval_sec,
        )
        self.config_path = config_path
        self.use_agent_cam = bool(use_agent_cam)
        self.use_eye_in_hand = bool(use_eye_in_hand)
        self.sim_steps_per_action = int(sim_steps_per_action)
        self.scene_overrides = scene_overrides
        self.image_keys = tuple(
            key
            for key, enabled in (
                ("agentview_image", self.use_agent_cam),
                ("robot0_eye_in_hand_image", self.use_eye_in_hand),
            )
            if enabled
        )

    def _video_frame(self, observation, world_id):
        images = [observation[key][world_id] for key in self.image_keys]
        if len(images) == 1:
            return images[0]
        spacer = np.full((images[0].shape[0], 16, 3), 255, dtype=np.uint8)
        return np.concatenate([images[0], spacer, images[1]], axis=1)

    def _make_recorders(self, episode_indices, global_step):
        recorders = {}
        paths = [None] * len(episode_indices)
        step_dir = pathlib.Path(self.output_dir).joinpath(
            "media", f"step_{global_step:08d}"
        )
        for local_id, global_id in enumerate(episode_indices):
            if not self.env_render_enabled[global_id]:
                continue
            split = self.env_prefixs[global_id].rstrip("/").replace("/", "_")
            seed = self.env_seeds[global_id]
            path = step_dir.joinpath(f"{split}_seed_{seed}.mp4")
            path.parent.mkdir(parents=True, exist_ok=True)
            recorder = VideoRecorder.create_h264(
                fps=self.fps,
                codec="h264",
                input_pix_fmt="rgb24",
                crf=self.crf,
                thread_type="FRAME",
                thread_count=1,
            )
            recorder.start(str(path))
            recorders[local_id] = recorder
            paths[local_id] = str(path)
        return recorders, paths

    @torch.no_grad()
    def _run_split(self, policy, episode_indices, global_step, description):
        seeds = [self.env_seeds[index] for index in episode_indices]
        recorders, video_paths = self._make_recorders(
            episode_indices, global_step
        )
        render_every = max(10 // self.fps, 1)

        def record_step(observation, active, step_counts):
            for world_id, recorder in recorders.items():
                if active[world_id] and step_counts[world_id] % render_every == 0:
                    recorder.write_frame(self._video_frame(observation, world_id))

        base_env = NewtonTaskVectorEnv(
            self.config_path,
            seeds,
            sim_steps_per_action=self.sim_steps_per_action,
            use_agent_cam=self.use_agent_cam,
            use_eye_in_hand=self.use_eye_in_hand,
            scene_overrides=self.scene_overrides,
        )
        self.env = BatchedMultiStepWrapper(
            base_env,
            n_obs_steps=self.n_obs_steps,
            n_action_steps=self.n_action_steps,
            max_episode_steps=self.max_steps,
            step_callback=record_step,
        )
        try:
            obs = self.env.reset()
            policy.reset()
            with tqdm.tqdm(
                total=self.max_steps,
                desc=description,
                leave=False,
                mininterval=self.tqdm_interval_sec,
            ) as progress:
                done = np.zeros(len(seeds), dtype=bool)
                while not np.all(done):
                    obs_dict = dict_apply(
                        self._prepare_obs(obs),
                        lambda value: torch.from_numpy(value).to(policy.device),
                    )
                    action = policy.predict_action(obs_dict)["action"]
                    action = action[:, : self.n_action_steps].cpu().numpy()
                    action = self._prepare_action(action)
                    before = int(np.max(self.env.step_count))
                    obs, _, done, _ = self.env.step(action)
                    after = int(np.max(self.env.step_count))
                    progress.update(after - before)
            return self.env.get_rewards(), video_paths
        finally:
            for recorder in recorders.values():
                recorder.stop()
            self.close()

    def run(self, policy, global_step=0):
        episode_count = len(self.env_seeds)
        all_video_paths = [None] * episode_count
        all_rewards = [None] * episode_count
        for prefix in ("train/", "test/"):
            indices = [
                index
                for index, episode_prefix in enumerate(self.env_prefixs)
                if episode_prefix == prefix
            ]
            if not indices:
                continue
            rewards, videos = self._run_split(
                policy,
                indices,
                global_step,
                f"Eval {type(self).__name__} {prefix.rstrip('/')}",
            )
            for index, reward, video in zip(
                indices, rewards, videos, strict=True
            ):
                all_rewards[index] = reward
                all_video_paths[index] = video
        return self._summarize_rollout(all_rewards, all_video_paths)
