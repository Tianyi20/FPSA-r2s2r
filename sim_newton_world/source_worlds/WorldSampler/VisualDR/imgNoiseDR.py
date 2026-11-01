"""Per-camera photometric randomization for Newton-rendered RGB arrays."""

from __future__ import annotations

import cv2
import numpy as np


class ImgNoiseDR:
    def __init__(self, seed: int = 42, camera_name: str = "camera", **_compat):
        self.rng = np.random.default_rng(int(seed))
        self.camera_name = str(camera_name)
        self.image_noise_cfg = None

    def reset(self):
        self.image_noise_cfg = None

    def sample_image_noise_randomization(
        self,
        brightness_range=(-14.0, 14.0),
        contrast_range=(0.85, 1.15),
        gamma_range=(0.88, 1.15),
        saturation_range=(0.85, 1.18),
        rgb_gain_range=(0.92, 1.08),
        gaussian_std_range=(0.0, 5.0),
        salt_pepper_prob_range=(0.0, 0.003),
        blur_prob_range=(0.0, 0.20),
        **_unused,
    ):
        self.image_noise_cfg = {
            "camera_name": self.camera_name,
            "brightness": float(self.rng.uniform(*brightness_range)),
            "contrast": float(self.rng.uniform(*contrast_range)),
            "gamma": float(self.rng.uniform(*gamma_range)),
            "saturation": float(self.rng.uniform(*saturation_range)),
            "rgb_gain": self.rng.uniform(*rgb_gain_range, size=3).astype(np.float32),
            "gaussian_std": float(self.rng.uniform(*gaussian_std_range)),
            "salt_pepper_prob": float(self.rng.uniform(*salt_pepper_prob_range)),
            "blur_prob": float(self.rng.uniform(*blur_prob_range)),
        }
        return self.image_noise_cfg

    def apply_image_noise(self, rgb):
        if self.image_noise_cfg is None:
            return np.asarray(rgb, dtype=np.uint8)
        cfg = self.image_noise_cfg
        image = np.asarray(rgb, dtype=np.float32) / 255.0
        image *= np.asarray(cfg["rgb_gain"], dtype=np.float32).reshape(1, 1, 3)
        image = np.clip(image, 0.0, 1.0)
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        hsv[..., 1] = np.clip(hsv[..., 1] * cfg["saturation"], 0.0, 1.0)
        image = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        image = (image - 0.5) * cfg["contrast"] + 0.5 + cfg["brightness"] / 255.0
        image = np.power(np.clip(image, 0.0, 1.0), max(cfg["gamma"], 1.0e-6)) * 255.0
        if cfg["gaussian_std"] > 0.0:
            image += self.rng.normal(0.0, cfg["gaussian_std"], size=image.shape)
        image = np.clip(image, 0.0, 255.0).astype(np.uint8)
        if self.rng.random() < cfg["blur_prob"]:
            image = cv2.GaussianBlur(image, (3, 3), 0)
        probability = cfg["salt_pepper_prob"]
        if probability > 0.0:
            mask = self.rng.random(image.shape[:2])
            image[mask < 0.5 * probability] = 0
            image[(mask >= 0.5 * probability) & (mask < probability)] = 255
        return image
