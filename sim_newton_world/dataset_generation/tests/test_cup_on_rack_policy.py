import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from CUDA_collectdata_newton import _prepare_episode_entries
from diffusion_policy.common.quaternion_util import align_quaternion_hemisphere, quaternion_reference
from source_worlds.WorldSampler.CupOnRackSim import BaseSimulation, CupOnRackSim


class CupOnRackPolicyTests(unittest.TestCase):
    def test_quaternion_sign_is_consistent_for_each_world(self):
        reference = np.array([[[0, 0, 0, 1]], [[0, -1, 0, 0]]], dtype=np.float32)
        quats = np.concatenate([reference, -reference], axis=1)
        stable_reference = quaternion_reference(reference)
        aligned = align_quaternion_hemisphere(quats, stable_reference)
        np.testing.assert_array_equal(aligned, np.repeat(stable_reference, 2, axis=1))
        np.testing.assert_array_equal(quaternion_reference(-reference), stable_reference)

    def test_policy_hold_resets_after_losing_contact_and_ignores_finished_worlds(self):
        sim = CupOnRackSim.__new__(CupOnRackSim)
        sim.fps = 120
        sim.policy_success_frames = np.array([0, 48, 60])
        sim._extraction_conditions = lambda: (np.array([True, False, False]), {})
        with patch.object(BaseSimulation, "step_policy"):
            for _ in range(5):
                sim.step_policy(None, frame_count=12, active_mask=np.array([True, True, False]))
        np.testing.assert_array_equal(sim.policy_success_frames, [60, 0, 60])
        np.testing.assert_array_equal(sim.get_policy_successes(), [True, False, True])

    def test_resume_preserves_complete_attempts_and_retries_partial_writes(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for index, text in enumerate((json.dumps({"success": True}), '{', json.dumps({"success": False}))):
                path = root / f"episode_{index:06d}"
                path.mkdir()
                (path / "episode_meta.json").write_text(text)
            entries, skipped = _prepare_episode_entries(root, 4, 43, False, resume_successes=True)
            self.assertEqual([entry["episode_id"] for entry in entries], [1, 3])
            self.assertEqual([entry["success"] for entry in skipped], [True, False])
            self.assertFalse((root / "episode_000001").exists())
