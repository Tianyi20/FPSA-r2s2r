"""Quality-first selection using Initial Archive's relative SE(3) metric."""

from __future__ import annotations
import hashlib
import math
from collections import defaultdict
from dataclasses import replace
import numpy as np
from sim_newton_world.archive_compression import relative_pose_distance


def relative_scene_distance(
    first, second, edges, *, translation_scale, rotation_scale_deg
):
    if not edges:
        return 0.0
    poses = np.asarray(
        [
            [np.linalg.inv(h.poses[a]) @ h.poses[b] for a, b in edges]
            for h in (first, second)
        ]
    )
    return float(
        relative_pose_distance(
            poses[:, :, :3, 3],
            poses[:, :, :3, :3],
            0,
            translation_scale=translation_scale,
            rotation_scale_rad=math.radians(rotation_scale_deg),
        )[1]
    )


def stable_scene_id(scene):
    if scene.lineage.hypothesis_id:
        return scene.lineage.hypothesis_id
    digest = hashlib.sha256(str(scene.lineage.source_seed_id).encode())
    for name, pose in sorted(scene.hypothesis.poses.items()):
        digest.update(name.encode())
        digest.update(np.asarray(pose, dtype=np.float64).tobytes())
    return digest.hexdigest()


class GeometryAwareDeduplicator:
    def __init__(
        self, edges, *, distance_threshold, translation_scale, rotation_scale_deg
    ):
        self.edges = tuple(edges)
        self.distance_threshold = float(distance_threshold)
        self.translation_scale = float(translation_scale)
        self.rotation_scale_deg = float(rotation_scale_deg)
        if (
            self.distance_threshold < 0
            or min(self.translation_scale, self.rotation_scale_deg) <= 0
        ):
            raise ValueError("Invalid diversity distance/scales")

    @staticmethod
    def geometry_key(geometry_keys):
        return tuple(sorted(geometry_keys.items()))

    def select(self, scenes):
        groups = defaultdict(list)
        for scene in scenes:
            if np.isfinite(scene.validation.quality):
                groups[self.geometry_key(scene.geometry_keys)].append(scene)
        output = []
        for key in sorted(groups):
            selected = []
            provenance = []
            for scene in sorted(
                groups[key], key=lambda s: (-s.validation.quality, stable_scene_id(s))
            ):
                duplicate = next(
                    (
                        i
                        for i, kept in enumerate(selected)
                        if relative_scene_distance(
                            kept.hypothesis,
                            scene.hypothesis,
                            self.edges,
                            translation_scale=self.translation_scale,
                            rotation_scale_deg=self.rotation_scale_deg,
                        )
                        < self.distance_threshold
                    ),
                    None,
                )
                origins = set(scene.merged_source_ids) | {scene.lineage.source_seed_id}
                if duplicate is None:
                    selected.append(scene)
                    provenance.append(origins)
                else:
                    provenance[duplicate].update(origins)
            start_id = len(output)
            output.extend(
                replace(
                    scene,
                    scene_id=start_id + i,
                    merged_source_ids=tuple(sorted(provenance[i])),
                )
                for i, scene in enumerate(selected)
            )
        return output


def passes_quality(snapshot, threshold):
    return bool(
        np.isfinite(snapshot.quality)
        and snapshot.quality > threshold
        and all(snapshot.required_contacts.values())
        and not snapshot.forbidden_contact_detected
    )
