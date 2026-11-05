from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from sim_newton_world.PhysicsDR.core import (
    PLANE,
    DescriptorEntry,
    HypothesisCodec,
    PoseDescriptor,
    SearchBounds,
    StagePlan,
    compose_child_pose,
    sam3d_local_vertices,
    sam3d_nominal_pose,
)


REPOSITORY = Path(__file__).resolve().parents[3]
DATASET = REPOSITORY / "source_worlds/WorldSampler/dataset/ExtractCupOnRack"
RECONSTRUCTION = DATASET / (
    "ExtractCupOnRack_manipulated_cup_mug_tree_static_cup_multiobj_"
    "s1a30_s2e30_20261102_213253"
)
OBJECT_NAMES = ("mug_tree", "manipulated_cup", "static_cup")


class Sam3DAssetTests(unittest.TestCase):
    def test_canonical_assets_reconstruct_world_meshes(self) -> None:
        with np.load(DATASET / "da3_output.npz", allow_pickle=False) as metadata:
            camera_to_world = np.asarray(metadata["extrinsics"][0], dtype=np.float64)

        for name in OBJECT_NAMES:
            object_dir = RECONSTRUCTION / name
            canonical = trimesh.load(
                object_dir / "result.obj", force="mesh", process=False
            )
            world = trimesh.load(
                object_dir / "mesh_World_frame/object_world.obj",
                force="mesh",
                process=False,
            )
            with np.load(object_dir / "params.npz", allow_pickle=False) as params:
                local = sam3d_local_vertices(
                    canonical.vertices, np.asarray(params["scale"]).reshape(3)
                )
                pose = sam3d_nominal_pose(
                    np.asarray(params["translation"]).reshape(3),
                    np.asarray(params["rotation"]).reshape(4),
                    camera_to_world,
                )
            reconstructed = local @ pose[:3, :3].T + pose[:3, 3]
            error = np.max(
                np.linalg.norm(reconstructed - np.asarray(world.vertices), axis=1)
            )
            self.assertLess(error, 1.0e-6, msg=f"{name}: {error}")


class ObjectLocalSamplingTests(unittest.TestCase):
    def setUp(self) -> None:
        nominal = np.eye(4)
        nominal[:3, :3] = Rotation.from_euler(
            "xyz", (20.0, -15.0, 35.0), degrees=True
        ).as_matrix()
        nominal[:3, 3] = (0.3, -0.1, 0.2)
        self.nominal = nominal
        self.assets = {
            "object": SimpleNamespace(
                nominal_pose=nominal,
                extents=np.asarray((0.2, 0.3, 0.4)),
            )
        }
        self.bounds = {
            "object": SearchBounds(
                translation=np.asarray((0.02, 0.03, 0.04)),
                rotation=np.deg2rad((10.0, 12.0, 14.0)),
                com_fraction=np.asarray((0.1, 0.1, 0.1)),
            )
        }
        self.plan = StagePlan(
            index=0,
            unit=("object",),
            conditioned_on=(PLANE,),
            references={"object": PLANE},
        )

    def test_identity_solution_returns_nominal_pose(self) -> None:
        hypothesis = HypothesisCodec(
            self.plan, self.assets, self.bounds
        ).decode(np.zeros(9), None)
        np.testing.assert_allclose(hypothesis.poses["object"], self.nominal)

    def test_pose_perturbation_is_right_multiplied(self) -> None:
        solution = np.asarray((0.5, -0.25, 0.75, 0.2, -0.3, 0.4, 0.0, 0.0, 0.0))
        hypothesis = HypothesisCodec(
            self.plan, self.assets, self.bounds
        ).decode(solution, None)
        delta = np.eye(4)
        delta[:3, 3] = solution[:3] * self.bounds["object"].translation
        delta[:3, :3] = Rotation.from_rotvec(
            solution[3:6] * self.bounds["object"].rotation
        ).as_matrix()
        np.testing.assert_allclose(
            hypothesis.poses["object"], self.nominal @ delta, atol=1.0e-12
        )

    def test_descriptor_recovers_local_pose_coordinates(self) -> None:
        solution = np.asarray((0.5, -0.25, 0.75, 0.2, -0.3, 0.4, 0.0, 0.0, 0.0))
        hypothesis = HypothesisCodec(
            self.plan, self.assets, self.bounds
        ).decode(solution, None)
        descriptor = PoseDescriptor(
            (DescriptorEntry("object", PLANE),), self.assets, self.bounds
        )
        np.testing.assert_allclose(
            descriptor.measure(hypothesis), solution[:6], atol=1.0e-12
        )

    def test_child_descriptor_uses_child_local_frame(self) -> None:
        parent = np.eye(4)
        parent[:3, :3] = Rotation.from_euler(
            "z", 60.0, degrees=True
        ).as_matrix()
        parent[:3, 3] = (0.2, 0.1, 0.05)
        child = self.nominal.copy()
        assets = {
            "parent": SimpleNamespace(nominal_pose=parent, extents=np.ones(3)),
            "object": SimpleNamespace(
                nominal_pose=child,
                extents=self.assets["object"].extents,
            ),
        }
        plan = StagePlan(
            index=1,
            unit=("object",),
            conditioned_on=("parent",),
            references={"object": "parent"},
        )
        solution = np.asarray((0.4, 0.2, -0.3, -0.2, 0.1, 0.3, 0.0, 0.0, 0.0))
        hypothesis = HypothesisCodec(plan, assets, self.bounds).decode(solution, None)
        descriptor = PoseDescriptor(
            (DescriptorEntry("object", "parent"),), assets, self.bounds
        )
        np.testing.assert_allclose(
            descriptor.measure(hypothesis), solution[:6], atol=1.0e-12
        )

    def test_composition_is_identity_at_nominal_parent(self) -> None:
        child = np.eye(4)
        child[:3, :3] = Rotation.from_euler("z", 22.0, degrees=True).as_matrix()
        child[:3, 3] = (0.1, 0.2, 0.3)
        np.testing.assert_allclose(
            compose_child_pose(self.nominal, self.nominal, child), child, atol=1.0e-12
        )

    def test_composition_transports_child_with_parent(self) -> None:
        child = np.eye(4)
        child[:3, 3] = (0.1, 0.2, 0.3)
        parent_delta = np.eye(4)
        parent_delta[:3, :3] = Rotation.from_euler(
            "y", 15.0, degrees=True
        ).as_matrix()
        parent_delta[:3, 3] = (0.02, -0.03, 0.01)
        sampled_parent = parent_delta @ self.nominal
        np.testing.assert_allclose(
            compose_child_pose(sampled_parent, self.nominal, child),
            parent_delta @ child,
            atol=1.0e-12,
        )


if __name__ == "__main__":
    unittest.main()
