import pybullet as p
import numpy as np

from sim_world.Env_Assembly import AssemblyEnv
from diffusion_policy.common.BulletBridge_util import (
    action_rot6d_to_quat_xyzw_np,
    quat_xyzw_to_rot6d_np,
)
from diffusion_policy.env_runner.fpsa_image_runner import FPSAImageRunner
from diffusion_policy.gym_util.multistep_wrapper import MultiStepWrapper
from diffusion_policy.gym_util.video_recording_wrapper import VideoRecordingWrapper, VideoRecorder
from diffusion_policy.model.common.rotation_transformer import RotationTransformer


class AssemblyEnvRunner(FPSAImageRunner):
    def __init__(self, output_dir,            
                 max_steps=2000,
                 n_obs_steps=2,
                 n_action_steps=8,
                 use_agent_cam = True,
                 use_fisheye_cam = True,
                 # How many envs as env runners
                 train_start_seed=43,
                 test_start_seed=20043,
                 n_train=10,
                 n_train_vis=3,
                 n_test=12,
                 n_test_vis=6,
                 fps=10,
                 crf=22,
                 video_file_path = None, # None to disable video recording
                 n_envs=None,
                 tqdm_interval_sec=5.0,
                 rotation_rep='quaternion',
                 ):

        if rotation_rep not in ('quaternion', 'rotation_6d'):
            raise ValueError(
                "rotation_rep must be 'quaternion' or 'rotation_6d', "
                f"got {rotation_rep!r}"
            )
        self.rotation_rep = rotation_rep
        self.rotation_transformer = None
        if rotation_rep == 'rotation_6d':
            self.rotation_transformer = RotationTransformer(
                from_rep='quaternion',
                to_rep='rotation_6d',
            )

        steps_per_render = max(10 // fps, 1)
        def env_fn():
            return MultiStepWrapper(
                VideoRecordingWrapper(
                    AssemblyEnv(
                        sim_steps_per_action=12,
                        connection_mode=p.DIRECT,
                        seed = 46,
                        use_agent_cam= use_agent_cam,
                        use_fisheye_cam= use_fisheye_cam
                        ),
                    video_recoder=VideoRecorder.create_h264(
                        fps=fps,
                        codec='h264',
                        input_pix_fmt='rgb24',
                        crf=crf,
                        thread_type='FRAME',
                        thread_count=1
                    ),
                    file_path= None,
                    steps_per_render=steps_per_render
                ),
                n_obs_steps=n_obs_steps,
                n_action_steps=n_action_steps,
                max_episode_steps=max_steps
            )

        super().__init__(output_dir, env_fn,
            max_steps=max_steps, n_obs_steps=n_obs_steps, n_action_steps=n_action_steps,
            train_start_seed=train_start_seed, test_start_seed=test_start_seed,
            n_train=n_train, n_train_vis=n_train_vis, n_test=n_test, n_test_vis=n_test_vis,
            fps=fps, crf=crf, n_envs=n_envs, tqdm_interval_sec=tqdm_interval_sec)

    def _prepare_obs(self, obs):
        result = super()._prepare_obs(obs)
        if self.rotation_rep == 'quaternion':
            return result

        if 'robot0_eef_quat' in result:
            quat_xyzw = np.asarray(
                result.pop('robot0_eef_quat'), dtype=np.float32)
            result['robot0_eef_rot6d'] = quat_xyzw_to_rot6d_np(
                quat_xyzw, self.rotation_transformer)
        elif 'robot0_eef_rot6d' in result:
            result['robot0_eef_rot6d'] = np.asarray(
                result['robot0_eef_rot6d'], dtype=np.float32)
        else:
            raise KeyError(
                "Expected observation to contain 'robot0_eef_quat' or "
                "'robot0_eef_rot6d'."
            )
        return result

    def _prepare_action(self, action):
        if self.rotation_rep == 'quaternion':
            return action
        return action_rot6d_to_quat_xyzw_np(
            action, self.rotation_transformer)
