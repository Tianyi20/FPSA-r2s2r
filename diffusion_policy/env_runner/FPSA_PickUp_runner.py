"""Newton rollout runner for the FPSA pick-up task."""

from diffusion_policy.env_runner.newton_image_runner import NewtonImageRunner


class PickUpEnvRunner(NewtonImageRunner):
    def __init__(
        self,
        output_dir,
        max_steps=2000,
        n_obs_steps=2,
        n_action_steps=8,
        train_start_seed=43,
        test_start_seed=20043,
        n_train=10,
        n_train_vis=3,
        n_test=12,
        n_test_vis=6,
        fps=10,
        crf=22,
        video_file_path=None,
        tqdm_interval_sec=5.0,
    ):
        del video_file_path
        super().__init__(
            output_dir,
            config_path="sim_newton_world/Config_PickUp.yaml",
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
            use_agent_cam=True,
            use_eye_in_hand=False,
        )
