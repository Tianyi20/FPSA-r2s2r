from __future__ import annotations

import json
from contextlib import ExitStack
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from sim_newton_world.PhysicsDR.GeometrySampling.catalog import FPSAGeometryCatalog
from sim_newton_world.PhysicsDR.GeometrySampling.config import (
    DatasetVisualizationConfig,
    GeometryDatasetRuntimeConfig,
)
from sim_newton_world.PhysicsDR.GeometrySampling.feedback import (
    EmptyPositiveSeedPool,
    PositiveSeedPool,
    SeededPhysicsFeedbackEmitter,
)
from sim_newton_world.PhysicsDR.GeometrySampling.models import (
    BranchLineage,
    PhysicsSnapshot,
    SceneRecord,
)
from sim_newton_world.PhysicsDR.GeometrySampling.scheduler import (
    AdaptiveCoverageScheduler,
    GeometryAwareDeduplicator,
    farthest_point_order,
    pack_geometry_epochs,
)
from sim_newton_world.PhysicsDR.GeometrySampling.visualization import (
    GeometryVisualizationManager,
)
from sim_newton_world.PhysicsDR.core import WorldHypothesis
from sim_newton_world.PhysicsDR.PoseTransfer.config import ContactConfig, load_config
from sim_newton_world.PhysicsDR.GeometrySampling.pipeline import GeometryDatasetPipeline


REPOSITORY = Path(__file__).resolve().parents[3]
DATASET = (
    REPOSITORY
    / "source_worlds/WorldSampler/dataset/ExtractCupOnRack/MV_SAM3D"
)


def fake_asset(name: str):
    source = DATASET / name / "result.obj"
    coacd = DATASET / name / "result_coacd.obj"
    return SimpleNamespace(
        name=name,
        source_path=str(source),
        coacd_path=str(coacd),
        geometry_signature=f"identity-{name}",
        scale=np.ones(3),
    )


class GeometryDatasetSamplingTest(unittest.TestCase):
    def test_cuponrack_catalog_enumerates_expected_valid_samples(self) -> None:
        assets = {
            name: fake_asset(name)
            for name in ("mug_tree", "manipulated_cup", "static_cup")
        }
        catalog = FPSAGeometryCatalog(
            dataset="CupOnRack",
            mesh_catalog=SimpleNamespace(),
            base_assets=assets,
            manifest_paths={
                "mug_tree": DATASET / "mug_tree/fpsa_aug_outputs/manifest.jsonl",
                "manipulated_cup": DATASET
                / "manipulated_cup/fpsa_aug_outputs/manifest.jsonl",
            },
        )
        trees = catalog.list_samples("mug_tree")
        cups = catalog.list_samples("manipulated_cup")
        self.assertEqual(len(trees), 10)
        self.assertEqual(len(cups), 125)
        self.assertEqual(trees[0].descriptor, (0.0,))
        self.assertEqual(trees[-1].descriptor, (1.0,))
        self.assertEqual(cups[0].descriptor, (0.0, 0.0, 0.0))
        self.assertEqual(cups[-1].descriptor, (1.0, 1.0, 1.0))
        identity = catalog.list_samples("static_cup")
        self.assertEqual(len(identity), 1)
        self.assertTrue(identity[0].identity)

    def test_catalog_core_does_not_depend_on_cuponrack_names(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sample_dir = root / "samples/example"
            sample_dir.mkdir(parents=True)
            obj = sample_dir / "example.obj"
            coacd = sample_dir / "example_coacd.obj"
            meta = sample_dir / "example_sample.yaml"
            obj.write_text("placeholder", encoding="utf-8")
            coacd.write_text("placeholder", encoding="utf-8")
            meta.write_text(
                "grid_indices: [1, 2]\ngrid_counts: [3, 5]\n",
                encoding="utf-8",
            )
            manifest = root / "samples/manifest.jsonl"
            manifest.write_text(
                json.dumps(
                    {
                        "ok": True,
                        "sample_id": 7,
                        "sample_name": "example",
                        "label": "shape",
                        "obj_path": str(obj),
                        "coacd_path": str(coacd),
                        "meta_path": str(meta),
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            asset = SimpleNamespace(
                name="arbitrary_object",
                source_path=str(obj),
                coacd_path=str(coacd),
                geometry_signature="identity",
                scale=np.ones(3),
            )
            catalog = FPSAGeometryCatalog(
                dataset="arbitrary",
                mesh_catalog=SimpleNamespace(),
                base_assets={"arbitrary_object": asset},
                manifest_paths={"arbitrary_object": manifest},
            )
            sample = catalog.list_samples("arbitrary_object")[0]
            self.assertEqual(sample.descriptor, (0.5, 0.5))
            self.assertEqual(sample.key, "arbitrary:arbitrary_object:7:" + sample.geometry_signature)

    def test_strict_feedback_rejects_empty_and_zero_objective_pools(self) -> None:
        pool = PositiveSeedPool(2)
        pool.merge(
            np.asarray(((0.0, 0.0), (0.2, 0.2))),
            np.asarray((0.0, -1.0)),
        )
        emitter = SeededPhysicsFeedbackEmitter(
            pool,
            bounds=np.asarray(((-1.0, 1.0), (-1.0, 1.0))),
            batch_size=32,
            seed=4,
        )
        with self.assertRaises(EmptyPositiveSeedPool):
            emitter.ask()

    def test_feedback_merges_positive_history_and_emits_16_replays(self) -> None:
        pool = PositiveSeedPool(2)
        pool.merge(np.asarray(((0.1, 0.1),)), np.asarray((0.3,)))
        pool.merge(np.asarray(((0.2, 0.2),)), np.asarray((0.8,)))
        pool.merge(np.asarray(((0.9, 0.9),)), np.asarray((0.0,)))
        self.assertEqual(len(pool.solutions), 2)
        self.assertAlmostEqual(pool.best_objective, 0.8)
        emitter = SeededPhysicsFeedbackEmitter(
            pool,
            bounds=np.asarray(((-1.0, 1.0), (-1.0, 1.0))),
            batch_size=32,
            sigma=0.01,
            seed=8,
        )
        values = emitter.ask()
        self.assertEqual(values.shape, (32, 2))
        np.testing.assert_allclose(values[:4], ((0.2, 0.2), (0.1, 0.1)) * 2)
        self.assertTrue(np.all(values >= -1.0))
        self.assertTrue(np.all(values <= 1.0))

    def test_epoch_packing_keeps_pairing_blocks_and_geometry_limit(self) -> None:
        pairings = [
            (geometry, index)
            for geometry in ("a", "b", "c")
            for index in range(3)
        ]
        epochs = pack_geometry_epochs(
            pairings,
            geometry_key=lambda value: value[0],
            max_geometries=2,
            max_worlds=128,
            worlds_per_pairing=32,
        )
        self.assertEqual(sum(epoch.pairing_count for epoch in epochs), 9)
        self.assertTrue(all(epoch.pairing_count <= 4 for epoch in epochs))
        self.assertTrue(all(len(epoch.geometry_keys) <= 2 for epoch in epochs))

    def test_farthest_point_seed_order_is_deterministic(self) -> None:
        values = ((0.0,), (0.2,), (1.0,), (0.6,))
        self.assertEqual(farthest_point_order(values), (0, 2, 3, 1))
        self.assertEqual(farthest_point_order(values), (0, 2, 3, 1))

    def test_coverage_requires_success_or_explicit_exhaustion(self) -> None:
        assets = {"mug_tree": fake_asset("mug_tree")}
        catalog = FPSAGeometryCatalog(
            dataset="CupOnRack",
            mesh_catalog=SimpleNamespace(),
            base_assets=assets,
            manifest_paths={
                "mug_tree": DATASET / "mug_tree/fpsa_aug_outputs/manifest.jsonl"
            },
        )
        samples = catalog.list_samples("mug_tree")[:2]
        scheduler = AdaptiveCoverageScheduler(samples)
        scheduler.record_attempt(samples[0].key, positive=True)
        scheduler.record_scene(samples[0].key)
        scheduler.record_attempt(samples[1].key, positive=False)
        self.assertFalse(scheduler.coverage_resolved())
        scheduler.exhaust(samples[1].key, "tested all seeds")
        self.assertTrue(scheduler.coverage_resolved())

    def test_geometry_aware_dedup_never_merges_different_meshes(self) -> None:
        first = WorldHypothesis(
            poses={"tree": np.eye(4), "cup": np.eye(4)}
        )
        second = first.copy()
        snapshot = PhysicsSnapshot(0.9, 0.0, 0.0, 0.0, {}, False)
        lineage = BranchLineage(1, 1, {})
        dedup = GeometryAwareDeduplicator(
            (("tree", "cup"),),
            distance_threshold=0.05,
            translation_scale=0.02,
            rotation_scale_deg=15.0,
        )
        scenes = [SceneRecord(0, first, {"tree": "a", "cup": "x"}, lineage, snapshot),
                  SceneRecord(1, second, {"tree": "a", "cup": "x"}, lineage, snapshot),
                  SceneRecord(2, second, {"tree": "b", "cup": "x"}, lineage, snapshot)]
        self.assertEqual(len(dedup.select(scenes)), 2)
        self.assertEqual(len(dedup.select(scenes[:2])), 1)

    def test_production_config_matches_requested_defaults(self) -> None:
        config = load_config(
            REPOSITORY / "sim_newton_world/PhysicsDR/configs/Config_GeometryDataset.yaml"
        )
        runtime = GeometryDatasetRuntimeConfig.from_mapping(
            config["dataset_generation"]
        )
        self.assertEqual(runtime.quality_threshold, 0.9)
        self.assertEqual(config["optimizer"]["hypothesis_count"], 256)
        self.assertEqual(runtime.batch.stage_1_max_worlds, 128)
        self.assertEqual(runtime.batch.stage_2_max_worlds, 128)
        self.assertEqual(runtime.batch.final_max_worlds, 128)
        self.assertEqual(runtime.dge.max_rounds, 5)
        self.assertEqual(runtime.dge.min_rounds, 1)
        self.assertEqual(runtime.final_duration, 10.0)
        self.assertTrue(runtime.visualization.enabled)
        self.assertTrue(runtime.visualization.every_dge_round)
        self.assertEqual(runtime.visualization.hypothesis_top_k, 32)
        self.assertEqual(runtime.visualization.rollout_top_k, 32)

    def test_visualization_records_every_exact_hypothesis_input(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = DatasetVisualizationConfig(
                enabled=True,
                hypotheses=False,
                rollouts=False,
            )
            manager = GeometryVisualizationManager(
                evaluator=SimpleNamespace(),
                config=config,
                output_dir=directory,
            )
            first = WorldHypothesis(poses={"object": np.eye(4)})
            second = first.copy()
            second.poses["object"][0, 3] = 0.1
            snapshots = (
                PhysicsSnapshot(0.0, 1.0, 2.0, 0.0, {"object->plane": False}, False),
                PhysicsSnapshot(0.9, 0.1, 0.2, 0.0, {"object->plane": True}, False),
            )
            event_id = manager.record(
                stage_name="stage_1_object",
                phase="bootstrap",
                group_id="pairing-7",
                iteration=0,
                hypotheses=(first, second),
                meshes={},
                snapshots=snapshots,
                duration=1.0,
                queue_rollout=True,
            )
            self.assertIsNotNone(event_id)
            manifest = Path(directory) / "visualization_manifest.jsonl"
            entry = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(entry["hypothesis_count"], 2)
            self.assertEqual(entry["video_status"], "disabled")
            payload = json.loads(Path(entry["data"]).read_text(encoding="utf-8"))
            self.assertEqual(len(payload["candidates"]), 2)
            self.assertAlmostEqual(
                payload["candidates"][1]["hypothesis"]["poses"]["object"][0][3],
                0.1,
            )
            self.assertEqual(payload["candidates"][1]["physics"]["quality"], 0.9)

    def test_visualization_config_rejects_unknown_fields(self) -> None:
        with self.assertRaises(ValueError):
            DatasetVisualizationConfig.from_mapping({"unknown": True})


class InputSelectionTest(unittest.TestCase):
    def build_pipeline(self, sampling):
        # Small arbitrary catalogs exercise selection without GPU initialization.
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        plan = root / "plan.json"
        plan.write_text("{}")
        names = ("tree", "cup")
        stages = [SimpleNamespace(index=i, name=name, unit=(name,))
                  for i, name in enumerate(names)]
        samples = {
            name: [SimpleNamespace(sample_id=i, key=f"{name}:{i}",
                                   object_name=name, descriptor=(float(i),))
                   for i in ids]
            for name, ids in (("tree", (7, 42, 99)), ("cup", (8, 101)))
        }
        sampler = SimpleNamespace(
            scene_graph=SimpleNamespace(stages=stages, object_names=names),
            assets={}, mesh_config={}, evaluator=SimpleNamespace(),
        )
        module = "sim_newton_world.PhysicsDR.GeometrySampling.pipeline."
        replacements = {
            "load_config": {"scene_graph": {"optimization_plan_path": str(plan)}},
            "QD_Sampling": sampler,
            "PoseTransferEngine": SimpleNamespace(contacts=ContactConfig(), parent_hypothesis_count=1),
            "SimulationBatchScheduler": SimpleNamespace(),
            "MeshCatalog": SimpleNamespace(),
            "FPSAGeometryCatalog": SimpleNamespace(
                list_samples=lambda name: samples[name],
                identity=lambda name: SimpleNamespace(key=f"{name}:identity")),
            "derive_relative_pose_edges": [],
        }
        with ExitStack() as stack:
            for name, result in replacements.items():
                stack.enter_context(patch(module + name, return_value=result))
            stack.enter_context(patch.object(
                GeometryDatasetPipeline, "_load_archive_seeds",
                return_value=[SimpleNamespace(seed_id=i) for i in (192, 2510, 3001)]))
            stack.enter_context(patch.object(
                GeometryDatasetPipeline, "_load_or_build_contact_cache", return_value={}))
            return GeometryDatasetPipeline(
                {"geometry": {"manifests": {name: name for name in names}},
                 "sampling": sampling}, repository=root)

    def test_all_available_inputs_without_fixed_counts(self):
        for sampling in ({}, {"composite_ids": None, "sample_ids": {"tree": None}}):
            with self.subTest(sampling=sampling):
                pipeline = self.build_pipeline(sampling)
                self.assertEqual([s.seed_id for s in pipeline.seeds], [192, 2510, 3001])
                self.assertEqual([s.sample_id for s in pipeline.tree_samples], [7, 42, 99])
                self.assertEqual([s.sample_id for s in pipeline.child_samples], [8, 101])

    def test_explicit_ids_select_from_entire_catalog(self):
        pipeline = self.build_pipeline({
            "composite_ids": [3001, 192],
            "sample_ids": {"tree": [99], "cup": [101]},
        })
        self.assertEqual([s.seed_id for s in pipeline.seeds], [3001, 192])
        self.assertEqual([s.sample_id for s in pipeline.tree_samples], [99])
        self.assertEqual([s.sample_id for s in pipeline.child_samples], [101])

    def test_smoke_preserves_explicit_sample_selection(self):
        from sim_newton_world.run_geometry_dataset import apply_overrides
        args = SimpleNamespace(
            composite_ids=[3001], mug_tree_samples=[99], cup_samples=[101],
            strategy="exhaustive", no_visualization=True, smoke=True,
        )
        config = apply_overrides({}, args)
        self.assertEqual(config["sampling"]["composite_ids"], [3001])
        self.assertEqual(config["sampling"]["sample_ids"],
                         {"mug_tree": [99], "manipulated_cup": [101]})
        self.assertNotIn("limits", config)
        self.assertEqual(config["optimizer"]["hypothesis_count"], 4)

    def test_unknown_selected_ids_fail(self):
        for sampling, message in (
            ({"composite_ids": [9999]}, "Composite IDs absent"),
            ({"sample_ids": {"tree": [9999]}}, "Unknown samples for tree"),
            ({"sample_ids": {"cup": [9999]}}, "Unknown samples for cup"),
        ):
            with self.subTest(sampling=sampling), self.assertRaisesRegex(ValueError, message):
                self.build_pipeline(sampling)


if __name__ == "__main__":
    unittest.main()
