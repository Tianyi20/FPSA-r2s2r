"""Write Newton observations in the dataset layout used by the old collector."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


class EpisodeWriter:
    def __init__(self, episode_dir, *, fps=10, if_agent_view=True, if_eye_in_hand=True, extra_meta=None):
        self.episode_dir = Path(episode_dir)
        self.episode_dir.mkdir(parents=True, exist_ok=True)
        self.fps = int(fps)
        self.if_agent_view = bool(if_agent_view)
        self.if_eye_in_hand = bool(if_eye_in_hand)
        self.extra_meta = dict(extra_meta or {})
        self.agent_writer = None
        self.eye_writer = None
        self.lowdim = {key: [] for key in (
            "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "action", "timestamp"
        )}

    def _writer(self, name, image):
        height, width = image.shape[:2]
        writer = cv2.VideoWriter(
            str(self.episode_dir / name),
            cv2.VideoWriter_fourcc(*"mp4v"),
            self.fps,
            (width, height),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Failed to open video writer: {self.episode_dir / name}")
        return writer

    def add_step(self, observation, action, timestamp):
        if self.if_agent_view:
            image = observation["agentview_image"]
            if self.agent_writer is None:
                self.agent_writer = self._writer("agentview.mp4", image)
            self.agent_writer.write(image[..., ::-1])
        if self.if_eye_in_hand:
            image = observation["robot0_eye_in_hand_image"]
            if self.eye_writer is None:
                self.eye_writer = self._writer("eye_in_hand.mp4", image)
            self.eye_writer.write(image[..., ::-1])
        for key in ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"):
            self.lowdim[key].append(observation[key])
        self.lowdim["action"].append(action)
        self.lowdim["timestamp"].append(float(timestamp))

    def close(self, *, success):
        for writer in (self.agent_writer, self.eye_writer):
            if writer is not None:
                writer.release()
        arrays = {
            key: np.asarray(values, dtype=np.float64 if key == "timestamp" else np.float32)
            for key, values in self.lowdim.items()
        }
        np.savez_compressed(self.episode_dir / "lowdim.npz", **arrays)
        metadata = {
            "success": bool(success),
            "num_steps": len(self.lowdim["timestamp"]),
            "fps": self.fps,
            **self.extra_meta,
        }
        metadata_path = self.episode_dir / "episode_meta.json"
        temp_path = metadata_path.with_suffix(".tmp")
        temp_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        temp_path.replace(metadata_path)
