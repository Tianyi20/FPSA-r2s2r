"""Geometry-group adapter for the shared relative-pose FPS compression."""

from __future__ import annotations
import hashlib
from collections import defaultdict
from dataclasses import replace
import numpy as np
from sim_newton_world.PhysicsDR.archive_compression import (
    ArchiveCompressionConfig,
    RelativePoseEdge,
    _farthest_point_sample,
    _relative_poses,
)


def stable_scene_id(scene):
    digest = hashlib.sha256(str(scene.lineage.source_seed_id).encode())
    for name, pose in sorted(scene.hypothesis.poses.items()):
        digest.update(name.encode())
        digest.update(np.asarray(pose, dtype=np.float64).tobytes())
    return scene.lineage.hypothesis_id or "", digest.hexdigest(), -scene.validation.quality


class GeometryAwareDeduplicator:
    def __init__(
        self, edges, *, distance_threshold, translation_scale, rotation_scale_deg,
        max_scenes_per_geometry=5,
    ):
        self.edges = tuple(RelativePoseEdge(a, b, "geometry") for a, b in edges)
        self.config = ArchiveCompressionConfig.from_mapping(dict(
            size_budget=max_scenes_per_geometry,
            distance_threshold=distance_threshold,
            translation_scale=translation_scale,
            rotation_scale_deg=rotation_scale_deg,
        ))
        self.group_reports = []

    @staticmethod
    def geometry_key(geometry_keys):
        return tuple(sorted(geometry_keys.items()))

    def select(self, scenes):
        # Reports describe this call's incremental pool, not discarded history.
        self.group_reports = []
        groups = defaultdict(list)
        for scene in scenes:
            if np.isfinite(scene.validation.quality):
                groups[self.geometry_key(scene.geometry_keys)].append(scene)
        output = []
        for key in sorted(groups):
            candidates = sorted(groups[key], key=stable_scene_id)
            translations, rotations = _relative_poses(
                [scene.hypothesis.poses for scene in candidates], self.edges
            )
            # Source IDs can repeat; stable ranks supply FPS's deterministic tie-break.
            fps = _farthest_point_sample(
                translations, rotations,
                np.asarray([scene.validation.quality for scene in candidates]),
                np.arange(len(candidates)), self.config,
            )
            selected = [candidates[index] for index in fps.selected_indices]
            provenance = [set() for _ in selected]
            for scene, rank in zip(candidates, fps.nearest_selected_ranks):
                provenance[rank].update(scene.merged_source_ids)
                provenance[rank].add(scene.lineage.source_seed_id)
            self.group_reports.append(dict(
                geometry_keys=dict(key), input_count=len(candidates),
                selected_count=len(selected),
                coverage_radius=float(np.max(fps.nearest_distances)),
                termination_reason=fps.termination_reason,
            ))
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
