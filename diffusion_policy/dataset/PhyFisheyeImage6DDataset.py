from typing import Dict
import copy

import numpy as np
import torch

from diffusion_policy.common.BulletBridge_util import (
    action_quat_xyzw_to_rot6d_np,
    quat_xyzw_to_rot6d_np,
)
from diffusion_policy.common.normalize_util import get_image_range_normalizer
from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.common.replay_buffer import ReplayBuffer
from diffusion_policy.common.sampler import (
    SequenceSampler,
    downsample_mask,
    get_val_mask,
)
from diffusion_policy.dataset.base_dataset import BaseImageDataset
from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.model.common.rotation_transformer import RotationTransformer


class PhyFisheyeImage6DDataset(BaseImageDataset):
    """Fisheye dataset exposing pose rotations and actions as rotation 6D.

    The zarr data remains unchanged: observations contain xyzw quaternions and
    actions are ``xyz + quat_xyzw + gripper``. Conversion happens lazily for
    samples and once over the low-dimensional arrays when fitting a normalizer.
    """

    obs_keys = (
        'agentview_image',
        'robot0_eye_in_hand_image',
        'robot0_eef_pos',
        'robot0_eef_quat',
        'robot0_gripper_qpos',
    )

    def __init__(self,
            zarr_path,
            horizon=1,
            pad_before=0,
            pad_after=0,
            seed=42,
            val_ratio=0.0,
            max_train_episodes=None,
            n_obs_steps=None,
            ):
        super().__init__()
        if n_obs_steps is not None and not 1 <= n_obs_steps <= horizon:
            raise ValueError('n_obs_steps must be between 1 and horizon')

        # PyTorch3D expects quaternion values in wxyz order. The conversion
        # helpers reorder the xyzw values stored by the FPSA environments.
        self.rotation_transformer = RotationTransformer(
            from_rep='quaternion',
            to_rep='rotation_6d',
        )
        self.replay_buffer = ReplayBuffer.create_from_path(zarr_path, mode='r')

        val_mask = get_val_mask(
            n_episodes=self.replay_buffer.n_episodes,
            val_ratio=val_ratio,
            seed=seed,
        )
        train_mask = downsample_mask(
            mask=~val_mask,
            max_n=max_train_episodes,
            seed=seed,
        )
        key_first_k = (
            {} if n_obs_steps is None
            else dict.fromkeys(self.obs_keys, n_obs_steps)
        )

        self.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer,
            sequence_length=horizon,
            pad_before=pad_before,
            pad_after=pad_after,
            episode_mask=train_mask,
            key_first_k=key_first_k,
        )
        self.train_mask = train_mask
        self.horizon = horizon
        self.pad_before = pad_before
        self.pad_after = pad_after
        self.n_obs_steps = n_obs_steps
        self.key_first_k = key_first_k

    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer,
            sequence_length=self.horizon,
            pad_before=self.pad_before,
            pad_after=self.pad_after,
            episode_mask=~self.train_mask,
            key_first_k=self.key_first_k,
        )
        val_set.train_mask = ~self.train_mask
        return val_set

    def get_normalizer(self, mode='limits', **kwargs):
        data = {
            'action': action_quat_xyzw_to_rot6d_np(
                self.replay_buffer['action'], self.rotation_transformer),
            'robot0_eef_pos': self.replay_buffer['robot0_eef_pos'],
            'robot0_eef_rot6d': quat_xyzw_to_rot6d_np(
                self.replay_buffer['robot0_eef_quat'],
                self.rotation_transformer,
            ),
            'robot0_gripper_qpos': self.replay_buffer['robot0_gripper_qpos'],
        }
        normalizer = LinearNormalizer()
        normalizer.fit(data=data, last_n_dims=1, mode=mode, **kwargs)
        normalizer['agentview_image'] = get_image_range_normalizer()
        normalizer['robot0_eye_in_hand_image'] = get_image_range_normalizer()
        return normalizer

    def __len__(self) -> int:
        return len(self.sampler)

    def _sample_to_data(self, sample):
        # Observations only need n_obs_steps; actions retain the full horizon.
        obs_slice = slice(self.n_obs_steps)
        robot0_eef_rot6d = quat_xyzw_to_rot6d_np(
            sample['robot0_eef_quat'][obs_slice],
            self.rotation_transformer,
        )
        action_rot6d = action_quat_xyzw_to_rot6d_np(
            sample['action'],
            self.rotation_transformer,
        )

        return {
            'obs': {
                'agentview_image': np.moveaxis(
                    sample['agentview_image'][obs_slice], -1, 1,
                ).astype(np.float32) / 255.0,
                'robot0_eye_in_hand_image': np.moveaxis(
                    sample['robot0_eye_in_hand_image'][obs_slice], -1, 1,
                ).astype(np.float32) / 255.0,
                'robot0_eef_pos': sample['robot0_eef_pos'][
                    obs_slice].astype(np.float32),
                'robot0_eef_rot6d': robot0_eef_rot6d,
                'robot0_gripper_qpos': sample['robot0_gripper_qpos'][
                    obs_slice].astype(np.float32),
            },
            # xyz(3) + rotation_6d(6) + gripper(1)
            'action': action_rot6d,
        }

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.sampler.sample_sequence(idx)
        return dict_apply(self._sample_to_data(sample), torch.from_numpy)
