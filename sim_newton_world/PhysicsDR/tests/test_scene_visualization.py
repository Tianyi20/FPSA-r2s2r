"""Final-data adapters and integration; no Blender required for these regressions."""
import copy
import importlib.util
from dataclasses import replace
from contextlib import nullcontext
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from sim_newton_world.scene_visualization import (
    FRAME, SceneVisualizationConfig, _composite_white, load_dataset_cameras,
    load_export, render_scenes, scene_records,
)


class SceneVisualizationTests(unittest.TestCase):
    def test_dataset_camera_selection_preserves_intrinsics_and_pose(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "da3_output.npz"
            poses = np.repeat(np.eye(4)[None], 2, axis=0)
            poses[1, :3, 3] = [0.4, 0.1, 0.7]
            intrinsic = [[130, 0, 51], [0, 120, 32], [0, 0, 1]]
            np.savez(archive, extrinsics=poses, extrinsics_convention="camera_to_world",
                     intrinsics=[intrinsic, intrinsic], depth=np.zeros((2, 64, 100)))
            camera, = load_dataset_cameras(archive, (1,))
            self.assertEqual(camera["source_index"], 1)
            self.assertEqual(camera["size"], [100, 64])
            self.assertEqual(camera["intrinsic"], intrinsic)
            np.testing.assert_array_equal(camera["camera_to_world"], poses[1])
            with self.assertRaisesRegex(ValueError, "outside the capture"):
                load_dataset_cameras(archive, (2,))

    def test_sampling_heatmaps_aggregate_sources_and_include_unused_ids(self):
        from matplotlib.figure import Figure
        from sim_newton_world.scene_visualization.sampling import render_sampling_heatmaps
        samples = {
            'manipulated_cup': [SimpleNamespace(key=f'cup:{i}', sample_id=i) for i in (2, 10, 99)],
            'mug_tree': [SimpleNamespace(key=f'tree:{i}', sample_id=i) for i in (1, 7)],
        }
        def keys(cup, tree):
            return {'manipulated_cup': f'cup:{cup}', 'mug_tree': f'tree:{tree}'}
        attempted = {(source, tuple(sorted(keys(cup, tree).items())))
                     for source, cup, tree in ((1, 2, 1), (2, 2, 1), (1, 10, 7))}
        scenes = [SimpleNamespace(geometry_keys=keys(10, 7)) for _ in range(2)]
        save = Figure.savefig
        def check_and_save(figure, *args, **kwargs):
            top, bottom = figure.axes[:2]
            np.testing.assert_array_equal(top.images[0].get_array(), [[2, 0, 0], [0, 1, 0]])
            np.testing.assert_array_equal(bottom.images[0].get_array(), [[0, 0, 0], [0, 2, 0]])
            self.assertEqual(len(figure.axes), 4)  # Two plots and separate colorbars.
            self.assertEqual(top.get_xlim(), bottom.get_xlim())
            self.assertEqual([t.get_text() for t in top.get_xticklabels()], ['2', '10', '99'])
            self.assertIn('Batch 0002 | Total Count: 3', top.get_title())
            self.assertIn('Total Count: 2', bottom.get_title())
            save(figure, *args, **kwargs)
        with tempfile.TemporaryDirectory() as directory, patch.object(Figure, 'savefig', check_and_save):
            output = Path(directory) / 'scene_visualization/batch_0002.png'
            render_sampling_heatmaps(samples, attempted, scenes, output, 2)
            self.assertTrue(output.is_file())

    def test_sampling_visualization_is_independent_of_blender(self):
        from sim_newton_world.PhysicsDR.GeometrySampling.pipeline import GeometryDatasetPipeline
        worker = object.__new__(GeometryDatasetPipeline)
        worker.raw_config = {'scene_visualization': {
            'visualize_configurations': False, 'visualize_sampling': True}}
        worker.samples_by_object = {}
        worker.attempted_combinations = set()
        worker.scenes = [object()]
        worker.output = Path('/tmp/unused_sampling_heatmaps')
        with patch('sim_newton_world.scene_visualization.sampling.render_sampling_heatmaps') as heatmaps, \
             patch('sim_newton_world.scene_visualization.render_scenes') as blender:
            worker._visualize_scenes(2, [])
            heatmaps.assert_called_once_with(worker.samples_by_object, worker.attempted_combinations,
                worker.scenes, worker.output / 'scene_visualization/batch_0002.png', 2)
            blender.assert_not_called()
            worker.raw_config['scene_visualization']['visualize_sampling'] = False
            worker._visualize_scenes(3, [])
            self.assertEqual(heatmaps.call_count, 1)

    def test_geometry_saves_render_input_without_launching_blender(self):
        from sim_newton_world.PhysicsDR.GeometrySampling.pipeline import GeometryDatasetPipeline
        worker = object.__new__(GeometryDatasetPipeline)
        worker.raw_config = {'scene_visualization': {'visualize_configurations': True}}
        worker.assets = {}
        worker.catalog, worker.engine, worker.sampler = Mock(), Mock(), Mock()
        with tempfile.TemporaryDirectory() as directory:
            worker.output = Path(directory)
            with patch('sim_newton_world.scene_visualization.scene_records', return_value=[]), \
                 patch('sim_newton_world.scene_visualization.render_scenes') as render, \
                 patch('shutil.which', side_effect=AssertionError('No Blender check during sampling')):
                job = worker._visualize_scenes(1, [])
                self.assertEqual(job, worker.output / 'scene_visualization/batch_0001/render_input.json')
                self.assertEqual(json.loads(job.read_text())['scenes'], [])
                render.assert_not_called()
                worker.engine.gpu.clear_cache.assert_not_called()
                worker.sampler.evaluator.release_gpu_memory.assert_not_called()
                worker.raw_config['scene_visualization']['visualize_configurations'] = False
                self.assertIsNone(worker._visualize_scenes(2, []))

    def test_controller_waits_for_process_exit_and_preserves_export_on_render_failure(self):
        import os
        import sim_newton_world.run_geometry_dataset as entry
        real_run = subprocess.run
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            dataset = output / 'scenes.jsonl'
            job = output / 'scene_visualization/batch_0001/render_input.json'
            marker = output / 'child_pid'
            def sampling(command, **kwargs):
                receipt = command[command.index('--sampling-result') + 1]
                # A real child exports data and writes the receipt before exiting.
                code = """import json, os, pathlib, sys
out, receipt, job = map(pathlib.Path, sys.argv[1:])
(out/'child_pid').write_text(str(os.getpid()))
(out/'scenes.jsonl').write_text('exported dataset')
receipt.write_text(json.dumps({'output':str(out), 'render_inputs':[str(job)]}))
"""
                return real_run([sys.executable, '-c', code, str(output), receipt, str(job)], **kwargs)
            def rendering(path):
                self.assertEqual(path, str(job))
                self.assertEqual(dataset.read_text(), 'exported dataset')
                with self.assertRaises(ProcessLookupError):
                    os.kill(int(marker.read_text()), 0)
                raise RuntimeError('simulated Blender OOM')
            with patch('sys.argv', ['run_geometry_dataset']), \
                 patch.object(entry.subprocess, 'run', side_effect=sampling), \
                 patch('sim_newton_world.scene_visualization.render_saved_input', side_effect=rendering):
                with self.assertRaisesRegex(SystemExit, 'Dataset remains exported'):
                    entry.main()
            self.assertEqual(dataset.read_text(), 'exported dataset')

    def test_sampling_failure_never_launches_blender(self):
        import sim_newton_world.run_geometry_dataset as entry
        with patch('sys.argv', ['run_geometry_dataset']), \
             patch.object(entry.subprocess, 'run', side_effect=subprocess.CalledProcessError(1, 'sampling')), \
             patch('sim_newton_world.scene_visualization.render_saved_input') as render:
            with self.assertRaises(subprocess.CalledProcessError):
                entry.main()
            render.assert_not_called()

    def test_controller_import_does_not_load_physics(self):
        subprocess.run([sys.executable, '-c',
            "import sys; import sim_newton_world.run_geometry_dataset; "
            "assert not {'torch','warp','newton'} & sys.modules.keys()"], check=True)

    def test_standalone_replays_saved_batch_jobs(self):
        from sim_newton_world.scene_visualization import save_render_input, render_saved_input
        import sim_newton_world.run_scene_visualization as entry
        settings = SceneVisualizationConfig(visualize_configurations=True, workers=2)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            jobs = [save_render_input([{'scene_id': i}], output / f'batch_{i:04d}', settings)
                    for i in (1, 2)]
            with patch('sim_newton_world.scene_visualization.render_scenes') as render:
                render_saved_input(jobs[0])
                saved_settings = SceneVisualizationConfig.from_mapping(json.loads(jobs[0].read_text())['config'])
                self.assertEqual(render.call_args.args, ([{'scene_id': 1}], jobs[0].parent, saved_settings))
                render.reset_mock()
                with patch('sys.argv', ['run_scene_visualization', '--input', str(output), '--workers', '1']):
                    entry.main()
                self.assertEqual([c.args[1] for c in render.call_args_list], [j.parent for j in jobs])
                self.assertTrue(all(c.args[2].workers == 1 for c in render.call_args_list))

    def test_external_render_releases_allocators_and_restores_warp_threshold(self):
        import sim_newton_world.PhysicsDR.simulation as simulation
        evaluator = object.__new__(simulation.NewtonBatchEvaluator)
        evaluator.device = SimpleNamespace(is_cuda=True, ordinal=0, free_memory=1024**3)
        evaluator.clear_batch_cache = Mock()
        torch = Mock()
        torch.cuda.device.return_value = nullcontext()
        torch.cuda.is_initialized.return_value = True
        with patch.dict(sys.modules, {'torch': torch}), patch.object(simulation, 'wp') as wp, \
             patch.object(simulation.gc, 'collect') as collect:
            wp.is_mempool_supported.return_value = True
            wp.get_mempool_release_threshold.return_value = 12345
            evaluator.release_gpu_memory()
            evaluator.clear_batch_cache.assert_called_once()
            collect.assert_called_once()
            torch.cuda.empty_cache.assert_called_once()
            self.assertEqual([call.args[1] for call in wp.set_mempool_release_threshold.call_args_list],
                             [0, 12345])
            self.assertEqual(wp.synchronize_device.call_count, 2)

    def test_collision_cache_release_preserves_statistics(self):
        from sim_newton_world.PhysicsDR.PoseTransfer.gpu_optimizer import BatchedHypothesisEngine
        engine = object.__new__(BatchedHypothesisEngine)
        engine.device = 'cuda:0'
        start, stop = Mock(), Mock()
        start.elapsed_time.return_value = 250
        engine.sessions = {'session': SimpleNamespace(calls=5, timings=[(start, stop)])}
        engine.seed_cache = {'seed': object()}
        engine.scaled_cache = {'scaled': object()}
        engine.local_cache = {'local': object()}
        engine.retired_collision_calls = 3
        engine.retired_collision_seconds = 0.5
        with patch('torch.cuda.synchronize'):
            engine.clear_cache()
            engine.clear_cache()
        self.assertEqual(engine.retired_collision_calls, 8)
        self.assertEqual(engine.retired_collision_seconds, 0.75)
        self.assertTrue(all(not getattr(engine, key) for key in
                            ('sessions', 'seed_cache', 'scaled_cache', 'local_cache')))

    def test_gpu_backend_preference_and_no_cpu_fallback(self):
        from sim_newton_world import scene_visualization
        for available, expected in ((('CPU', 'CUDA', 'OPTIX'), 'OPTIX'),
                                    (('CPU', 'CUDA'), 'CUDA'), (('CPU',), None)):
            with self.subTest(available=available):
                devices = [SimpleNamespace(type=kind, name=kind, use=True) for kind in available]
                preferences = SimpleNamespace(devices=devices, get_devices=Mock())
                bpy = SimpleNamespace(context=SimpleNamespace(preferences=SimpleNamespace(
                    addons={'cycles': SimpleNamespace(preferences=preferences)})))
                spec = importlib.util.spec_from_file_location('render_gpu_test',
                    Path(scene_visualization.__file__).with_name('blender_render.py'))
                module = importlib.util.module_from_spec(spec)
                with patch.dict(sys.modules, {'bpy': bpy,
                        'mathutils': SimpleNamespace(Matrix=Mock(), Vector=Mock())}):
                    spec.loader.exec_module(module)
                scene = SimpleNamespace(cycles=SimpleNamespace(device='CPU'))
                if expected is None:
                    with self.assertRaisesRegex(RuntimeError, 'No Cycles GPU'):
                        module.configure_gpu(scene)
                else:
                    backend, _ = module.configure_gpu(scene)
                    self.assertEqual(backend, expected)
                    self.assertEqual(scene.cycles.device, 'GPU')
                    self.assertEqual([d.type for d in devices if d.use], [expected])

    def fixture(self, directory):
        mesh = directory / 'visual.obj'
        mesh.write_text('v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n')
        assets = {'cup': dict(source_path=str(mesh), scale=[2, 3, 4],
                              local_frame_convention=FRAME)}
        row = dict(composite_id=7, hypothesis={'poses': {'cup': np.eye(4).tolist()}},
                   validation={'passed': True})
        (directory / 'mesh_manifest.json').write_text(json.dumps({'objects': assets}))
        (directory / 'compressed_initial_archive.json').write_text(json.dumps([row]))
        (directory / 'validated_initial_archive.json').write_text(json.dumps([row, row]))
        return assets, row

    def test_optional_dependency_and_disabled_no_side_effects(self):
        with tempfile.TemporaryDirectory() as directory, patch('shutil.which') as which, \
                patch('subprocess.run') as run:
            output = Path(directory) / 'absent'
            render_scenes([], output, SceneVisualizationConfig())
            self.assertFalse(output.exists())
            which.assert_not_called()
            run.assert_not_called()
        result = subprocess.run([sys.executable, '-c',
            'import sys; import sim_newton_world.scene_visualization; '
            'assert not set(("bpy", "newton", "warp", "torch")) & sys.modules.keys()'],
            capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_white_composite_preserves_foreground_and_soft_shadow(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'render.png'
            image = Image.new('RGBA', (3, 1))
            image.putdata([(20, 80, 150, 255), (0, 0, 0, 0), (0, 0, 0, 128)])
            image.save(path)
            _composite_white(path)
            with Image.open(path) as result:
                self.assertEqual(result.mode, 'RGB')
                self.assertEqual(np.asarray(result).tolist(), [[[20, 80, 150], [255, 255, 255], [127, 127, 127]]])

    def test_configuration_validation(self):
        for settings in ({'render_modes': ['wrong']},
                         {'workers': 0}, {'workers': True}, {'samples': 0}, {'samples': True}, {'edge_normals_subdivision': 3},
                         {'resolution': [0, 512]}, {'views': [[45, 91]]},
                         {'views': []}, {'visualize_configurations': 'false'}, {'visualize_sampling': 'false'}, {'unknown': 1}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                SceneVisualizationConfig.from_mapping(settings)

    def test_archive_loads_only_compressed_and_preserves_transform(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            assets, row = self.fixture(directory)
            original = copy.deepcopy(row)
            scenes, _ = load_export(directory)
            self.assertEqual(len(scenes), 1)
            self.assertEqual(scenes[0]['scene_id'], 7)
            self.assertEqual(scenes[0]['objects'][0]['pose'], row['hypothesis']['poses']['cup'])
            self.assertEqual(scenes[0]['objects'][0]['scale'], [2, 3, 4])
            self.assertEqual(row, original)
            with self.assertRaises(ValueError):
                load_export(directory / 'validated_initial_archive.json')

    def test_dataset_uses_visual_mesh_and_geometry_group(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            assets, row = self.fixture(directory)
            variant = directory / 'variant.obj'
            variant.write_text(assets['cup']['source_path'])
            ref = dict(dataset='test', object_name='cup', sample_id=5,
                       geometry_signature='abc', obj_path=str(variant), coacd_path='MISSING_coacd.obj')
            row.update(scene_id=2, geometry_keys={'cup': 'test:cup:5:abc'}, merged_source_ids=[7, 9])
            (directory / 'geometry_manifest.json').write_text(json.dumps({'objects': {'cup': [ref]}}))
            (directory / 'scenes.jsonl').write_text(json.dumps(row)+'\n')
            scenes, _ = load_export(directory)
            self.assertEqual(scenes[0]['objects'][0]['mesh'], str(variant))
            self.assertEqual(scenes[0]['source_ids'], [7, 9])
            other = copy.deepcopy(row)
            other['hypothesis']['poses']['cup'][0][3] = 1
            both = scene_records([row, other], assets, {'objects': {'cup': [ref]}})
            self.assertEqual(both[0]['group'], both[1]['group'])
            self.assertNotEqual(both[0]['objects'][0]['pose'], both[1]['objects'][0]['pose'])
            self.assertNotEqual(both[0]['group'], scene_records([{'hypothesis': row['hypothesis']}], assets)[0]['group'])

    def test_legacy_export_limit_is_ignored(self):
        settings = SceneVisualizationConfig.from_mapping({'max_scenes': 64})
        self.assertFalse(hasattr(settings, 'max_scenes'))

    def test_empty_and_failed_blender(self):
        settings = replace(SceneVisualizationConfig(), visualize_configurations=True, gallery=False)
        with tempfile.TemporaryDirectory() as directory, patch('shutil.which', return_value=None):
            render_scenes([], directory, settings)
            self.assertEqual(json.loads((Path(directory)/'render_manifest.json').read_text())['renders'], [])
            with self.assertRaisesRegex(RuntimeError, 'Blender is not on PATH'):
                render_scenes([{'group': 'a'}], directory, settings)
        with tempfile.TemporaryDirectory() as directory, patch('shutil.which', return_value='/usr/bin/blender'), \
                patch('subprocess.run', return_value=SimpleNamespace(returncode=1)) as run:
            with self.assertRaisesRegex(RuntimeError, 'blender.log'):
                render_scenes([{'group': 'a'}], directory, settings)
            self.assertIn('--background', run.call_args.args[0])
            self.assertIn('--python-exit-code', run.call_args.args[0])

    def test_parallel_workers_cover_each_scene_once_with_shared_framing(self):
        settings = SceneVisualizationConfig(visualize_configurations=True, workers=2, gallery=False,
                                            render_modes=('edgeNormals',), views=((45, 25),))
        # More than the old 64-scene cap, including multiple geometry groups.
        records = [dict(group=f'g{i % 3}', scene_id=i) for i in range(70)]
        barrier = threading.Barrier(2)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            def run(command, **kwargs):
                index, count = map(int, command[-2:])
                # Both subprocess launch calls must overlap, not run sequentially.
                barrier.wait(timeout=5)
                job = json.loads(Path(command[-3]).read_text())
                self.assertEqual(job['scenes'], records)
                self.assertEqual(job['total_scenes'], 70)
                renders = []
                for scene_index in range(index, len(records), count):
                    name = f'image_{scene_index}.png'
                    from PIL import Image
                    Image.new('RGBA', (1, 1), (20, 50, 90, 255)).save(output / name)
                    renders.append(dict(scene_index=scene_index, image=name, mode='edgeNormals', view=0))
                (output / f'render_manifest.worker_{index:03d}.json').write_text(json.dumps(
                    dict(framing={'center': [0, 0, 0]}, renders=renders)))
                return SimpleNamespace(returncode=0)
            with patch('shutil.which', return_value='/usr/bin/blender'), patch('subprocess.run', side_effect=run):
                render_scenes(records, output, settings)
            manifest = json.loads((output / 'render_manifest.json').read_text())
            self.assertEqual([r['scene_index'] for r in manifest['renders']], list(range(70)))
            self.assertEqual(manifest['workers'], 2)

    def test_parallel_failure_does_not_publish_partial_gallery(self):
        settings = SceneVisualizationConfig(visualize_configurations=True, workers=2, gallery=True)
        barrier = threading.Barrier(2)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            def run(command, **kwargs):
                index = int(command[-2])
                barrier.wait(timeout=5)
                if index == 0:
                    return SimpleNamespace(returncode=1)
                (output / 'render_manifest.worker_001.json').write_text(json.dumps(
                    dict(framing={}, renders=[])))
                return SimpleNamespace(returncode=0)
            with patch('shutil.which', return_value='/usr/bin/blender'), patch('subprocess.run', side_effect=run):
                with self.assertRaisesRegex(RuntimeError, 'blender_worker_000.log'):
                    render_scenes([{'group': 'g'}, {'group': 'g'}], output, settings)
            self.assertFalse((output / 'render_manifest.json').exists())
            self.assertFalse((output / 'index.html').exists())

    def test_dataset_snapshot_is_after_dedup_before_export(self):
        from sim_newton_world.PhysicsDR.tests.test_adaptive_geometry_sampling import RunTests
        from sim_newton_world.PhysicsDR.GeometrySampling.pipeline import GeometryDatasetPipeline
        seen = []
        def snapshot(worker, iteration, batch_scenes):
            self.assertFalse(worker.qualified_scenes)
            worker._export.assert_not_called()
            seen.append(len(batch_scenes))
        with patch.object(GeometryDatasetPipeline, '_visualize_scenes', snapshot):
            worker = RunTests().run_worker(99, outcome='duplicate')
        self.assertTrue(seen)
        self.assertEqual(seen, [1, 0, 0])
        self.assertEqual(len(worker.scenes), 1)

    def test_batch_galleries_exclude_previous_survivors(self):
        from sim_newton_world.PhysicsDR.tests.test_adaptive_geometry_sampling import RunTests
        from sim_newton_world.PhysicsDR.GeometrySampling.pipeline import GeometryDatasetPipeline
        batches = []
        def snapshot(worker, iteration, batch_scenes):
            batches.append({tuple(sorted(s.geometry_keys.items())) for s in batch_scenes})
            self.assertEqual(sum(map(len, batches)), len(worker.scenes))
        with patch.object(GeometryDatasetPipeline, '_visualize_scenes', snapshot):
            worker = RunTests().run_worker(99)
        self.assertEqual(list(map(len, batches)), [2, 2, 1])
        self.assertEqual(len(set.union(*batches)), len(worker.scenes))

    def test_archive_hook_runs_after_compression(self):
        import sim_newton_world.run_initial_archive as entry
        config = {'scene_graph': {'optimization_plan_path': 'plan.json'},
                  'archive_compression': {'enabled': True},
                  'scene_visualization': {'visualize_configurations': True}}
        sampler = Mock()
        sampler.sample.return_value = [Mock(), Mock()]
        sampler.return_hypotheses.return_value = sampler.sample.return_value
        sampler.save.return_value = Path('/tmp/archive')
        compressed = SimpleNamespace(compressed_path=Path('/tmp/archive/compressed_initial_archive.json'),
            report={'selected_count': 1, 'source_count': 2, 'termination_reason': 'done', 'final_covering_radius': 0})
        calls = []
        sampler.evaluator.release_gpu_memory.side_effect = lambda: calls.append('release_batch')
        with patch.object(entry, 'parse_args', return_value=SimpleNamespace(config='unused', output=Path('/tmp/archive'), render=False)), \
             patch.object(entry, 'apply_overrides', return_value=config), \
             patch.object(entry, 'load_config', return_value=config), \
             patch.object(entry, 'QD_Sampling', return_value=sampler), \
             patch.object(entry, 'compress_initial_archive', side_effect=lambda *args: calls.append('compress') or compressed), \
             patch('sim_newton_world.scene_visualization.load_export', side_effect=lambda path: calls.append(path.name) or ([{}], {})), \
             patch('sim_newton_world.scene_visualization.render_scenes', side_effect=lambda *args: calls.append('render')):
            entry.main()
        self.assertEqual(calls, ['compress', 'compressed_initial_archive.json', 'release_batch', 'render'])


if __name__ == '__main__':
    unittest.main()
