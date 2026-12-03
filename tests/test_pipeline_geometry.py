"""Contract tests for joining existing tracking/2D outputs with the 3D stages.

Run: python -m unittest discover -s tests -v
Models and personal recordings are not required.
"""
import copy
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from geometry3d import pipeline_geometry as geometry
import pipeline
from processing import clean_datasource
from processing import video_processor


class DepthContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.info = {'name': 'clip.mp4', 'stem': 'clip', 'sha256': 'correct',
                     'width': 640, 'height': 480, 'fps': 12., 'frame_count': 2}

    def manifest(self, source):
        path = self.root / 'cached/processing_manifest.json'
        geometry.save(path, {'source': source})
        return path

    def test_same_name_different_video_is_not_reused(self):
        self.manifest({**self.info, 'sha256': 'original_not_undistorted'})
        self.assertIsNone(geometry.select_depth_run(self.root, self.info))

    def test_identical_bytes_can_be_renamed(self):
        p = self.manifest({**self.info, 'name': 'another_name.mp4', 'stem': 'another_name'})
        self.assertEqual(geometry.select_depth_run(self.root, self.info), p)

    def test_bad_timing_rejected_despite_matching_hash(self):
        self.manifest({**self.info, 'fps': 30.})
        with self.assertRaisesRegex(ValueError, 'timing'):
            geometry.select_depth_run(self.root, self.info)

    def test_bad_local_config_does_not_prevent_reusing_depth(self):
        p = self.manifest(self.info)
        config = self.root / 'lingbot.json'
        geometry.save(config, {'runtime': 'local', 'python': 'absent-python',
                               'repo': 'lingbot', 'checkpoint': 'weights.pt'})
        warning = geometry.preflight_depth_runtime(config, p.parent, self.root / 'output')
        self.assertIsInstance(warning, FileNotFoundError)
        reused = geometry.ensure_depth_run('clip.mp4', self.info, p.parent, self.root / 'work', config)
        self.assertEqual(reused, p)

    def test_missing_depth_does_not_fall_back_to_original_video(self):
        self.manifest({**self.info, 'sha256': 'other'})
        with self.assertRaisesRegex(ValueError, 'exact clip'):
            geometry.ensure_depth_run('clip.mp4', self.info, self.root, self.root / 'work')

    def test_provider_is_argv_based_and_reused_after_success(self):
        import numpy as np

        config = self.root / 'command.json'
        code = ("from pathlib import Path; import sys,numpy as np; p=Path(sys.argv[1]); "
                "p.mkdir(parents=True,exist_ok=True); "
                "(p/'source-frame.png').write_bytes(b'private'); "
                "[np.savez_compressed(p/f'frame_{i:06d}.npz',depth=np.ones((14,14,1)),"
                "depth_conf=np.ones((14,14)),images=np.zeros((3,14,14)),extra=np.ones(1),"
                "intrinsic=np.eye(3),extrinsic=np.eye(4)[:3]) for i in range(2)]")
        geometry.save(config, {'command': [sys.executable, '-c', code, '{predictions}']})
        workspace = self.root / 'work with spaces'
        manifest = geometry.ensure_depth_run('clip.mp4', self.info, self.root / 'empty', workspace, config)
        self.assertEqual(geometry.load(manifest)['source'], self.info)
        self.assertFalse(any(workspace.rglob('*.png')))
        frames = sorted((manifest.parent / self.info['stem']).glob('*.npz'))
        self.assertEqual(len(frames), 2)
        for frame in frames:
            with np.load(frame, allow_pickle=False) as archive:
                self.assertEqual(set(archive.files), {'depth', 'depth_conf', 'intrinsic', 'extrinsic'})
        with patch.object(geometry.subprocess, 'run', side_effect=AssertionError('Provider rerun')):
            again = geometry.ensure_depth_run('clip.mp4', self.info, self.root / 'empty', workspace, config)
        self.assertEqual(again, manifest)

    def test_shell_command_string_rejected(self):
        config = self.root / 'command.json'
        geometry.save(config, {'command': 'python arbitrary.py'})
        with self.assertRaisesRegex(ValueError, 'command array'):
            geometry.ensure_depth_run('clip.mp4', self.info, self.root / 'empty', self.root / 'work', config)

    def test_partial_provider_output_is_not_published_as_complete(self):
        config = self.root / 'command.json'
        geometry.save(config, {'command': [sys.executable, '-c', 'pass']})
        with self.assertRaisesRegex(ValueError, 'every frame'):
            geometry.ensure_depth_run('clip.mp4', self.info, self.root / 'empty', self.root / 'work', config)
        self.assertFalse((self.root / 'work/lingbot_run/processing_manifest.json').exists())


class PipelineCleanupContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_removes_temporary_undistorted_results_directory(self):
        temporary_results = self.root / '[TEMP]_undistorted_results'
        temporary_results.mkdir()
        (temporary_results / 'clip.mp4').touch()

        pipeline.delete_undistorted_results(self.root)

        self.assertFalse(temporary_results.exists())

    def test_missing_temporary_undistorted_results_directory_is_ok(self):
        pipeline.delete_undistorted_results(self.root)

    def test_source_cleanup_runs_before_raw_video_discovery(self):
        source = self.root / 'source'
        source.mkdir()
        events = []

        def cleanup(source_dir):
            events.append(('clean', Path(source_dir)))
            return {'duplicates': [], 'too_short': [], 'low_fps': []}

        def list_videos(source_dir):
            events.append(('list', Path(source_dir)))
            return []

        with patch.object(clean_datasource, 'clean_videos', side_effect=cleanup):
            with patch.object(pipeline, 'list_videos', side_effect=list_videos):
                with self.assertRaisesRegex(ValueError, 'No input videos'):
                    pipeline.run_pipeline(source_dir=source, output=self.root / 'output')

        self.assertEqual(events, [('clean', source.resolve()), ('list', source.resolve())])

    def test_3d_run_rejects_legacy_output(self):
        (self.root / 'old-clip' / 'geometry_3d').mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, 'fresh --output'):
            pipeline.run_pipeline(output=self.root, with_3d=True)

    def test_bad_local_config_stops_uncached_run_before_tracking(self):
        output = self.root / 'output'
        config = self.root / 'lingbot.json'
        geometry.save(config, {'runtime': 'local', 'python': 'absent-python',
                               'repo': 'lingbot', 'checkpoint': 'weights.pt'})
        with patch.object(pipeline, 'clean_source_videos') as cleanup, \
                patch.object(pipeline, 'run_trajectory_tracker') as tracker, \
                self.assertLogs('pipeline', level='ERROR'), \
                self.assertRaisesRegex(FileNotFoundError, 'LingBot Python executable missing'):
            pipeline.run_pipeline(source_dir=self.root, output=output, with_3d=True,
                                  lingbot_runs=self.root / 'empty', lingbot_command_config=config)
        cleanup.assert_not_called()
        tracker.assert_not_called()
        summary = geometry.load(output / 'pipeline_run.json')
        self.assertEqual(summary['status'], 'failed')
        self.assertIn('LingBot Python executable missing', summary['error'])

    def test_source_video_stages_only_the_selected_file_and_cleans_up_on_failure(self):
        source = self.root / 'source'
        source.mkdir()
        selected = source / 'one clip.mp4'
        selected.write_bytes(b'one clip')
        neighbour = source / 'other.mp4'
        neighbour.write_bytes(b'other clip')
        output = self.root / 'output'
        staged = {}

        def fail_pipeline(*, source_dir, **kwargs):
            staged.update({file.name: file.read_bytes() for file in source_dir.iterdir()})
            raise RuntimeError('Test failure')

        args = ['pipeline.py', '--source-video', str(selected), '--output', str(output)]
        with patch.object(sys, 'argv', args), \
                patch.object(pipeline, 'setup_logging', return_value=output / 'pipeline.log'), \
                patch.object(pipeline, 'run_pipeline', side_effect=fail_pipeline) as run, \
                self.assertRaises(SystemExit) as exit_code:
            pipeline.main()
        self.assertEqual(exit_code.exception.code, 1)
        self.assertEqual(staged, {selected.name: b'one clip'})
        scratch = run.call_args.kwargs['source_dir']
        self.assertNotEqual(scratch, source)
        self.assertFalse(scratch.exists())
        self.assertEqual(selected.read_bytes(), b'one clip')
        self.assertEqual(neighbour.read_bytes(), b'other clip')

    def test_raw_3d_tracking_clips_are_private_even_on_failure(self):
        source = self.root / 'source'
        output = self.root / 'output'
        source.mkdir()
        (source / 'input.mp4').touch()
        staging = []
        (source / '[TEMP]_undistorted_results').mkdir()
        (source / '[TEMP]_undistorted_results' / 'staged.mp4').write_bytes(b'private video')

        def failed_tracker(videos, source_dir, tracks, manifest, *args):
            staging.append(tracks.parent)
            self.assertNotEqual(tracks.parent, output)
            self.assertEqual(manifest.parent, tracks.parent)
            tracks.mkdir()
            (tracks / 'clip.mp4').write_bytes(b'private clip')
            raise RuntimeError('Tracking failed')

        with patch.object(clean_datasource, 'clean_videos', return_value={
            'duplicates': [], 'too_short': [], 'low_fps': []}):
            placement = {'lens': None, 'background': output / 'placement/background.png',
                         'scene': output / 'placement/background.json', 'reused': False}
            with patch.object(pipeline, 'run_placement', return_value=placement), \
                    patch.object(pipeline, 'run_trajectory_tracker', side_effect=failed_tracker):
                with self.assertLogs('pipeline', level='ERROR'), self.assertRaisesRegex(RuntimeError, 'Tracking failed'):
                    pipeline.run_pipeline(source_dir=source, output=output, with_3d=True, skip_undistort=True)
        self.assertEqual(len(staging), 1)
        self.assertFalse(staging[0].exists())
        self.assertFalse(any(output.rglob('*.mp4')))
        self.assertFalse((source / '[TEMP]_undistorted_results').exists())  # no video is left, even after a failure


class JoinContracts(unittest.TestCase):
    def setUp(self):
        def row(i, valid):
            return {'frame_index': i, 't': i / 12, 'track_id': 7, 'valid_3d': valid,
                    'contact_source': 'ankle_midpoint' if valid else 'not_detected',
                    'contact_confidence': .9 if valid else None,
                    'point_ground': [1, 2, 0] if valid else None,
                    'point_ground_estimated_m': [3, 6, 0] if valid else None,
                    'distances': {'main_bottom_centre': 2 if valid else None},
                    'distances_estimated_m': {'main_bottom_centre': 6 if valid else None},
                    'closure_rates': {'main_bottom_centre': None},
                    'closure_rates_estimated_m_per_s': {'main_bottom_centre': None}}
        self.depth = {'primary_track_id': 7, 'frames': [row(1, False), row(0, True)]}
        self.features = {'info': {'clip_video_sha256': 'correct', 'notes': 'old'},
                         'data': {'scene_summary': {}, 'frames': [
                             {'frame_index': i, 't': i / 12, 'scene_rel': {'target': {'dist_px': 17}}}
                             for i in range(2)]}}
        self.summary = {'source_video_sha256': 'correct', 'estimated_metric_calibration': {'assumed': True}}

    def join(self):
        return geometry.join_geometry(self.features, {'id': 7}, self.depth, self.summary)

    def test_joins_by_frame_and_keeps_2d_fields_and_nulls(self):
        result = self.join()
        self.assertEqual(result['data']['frames'][0]['geometry_3d']['distances_estimated_m']['main_bottom_centre'], 6)
        self.assertIsNone(result['data']['frames'][1]['geometry_3d']['distances_model']['main_bottom_centre'])
        self.assertEqual(result['data']['frames'][0]['scene_rel']['target']['dist_px'], 17)

    def test_whole_clip_geometry_is_explicitly_noncausal(self):
        result = self.join()
        self.assertFalse(result['info']['depth']['causal'])
        self.assertTrue(result['info']['depth']['scene_geometry_uses_whole_clip'])
        self.assertTrue(all(not entry['causal'] for entry in geometry.catalog_entries()))

    def test_duplicate_feature_frames_rejected(self):
        self.features['data']['frames'].append(copy.deepcopy(self.features['data']['frames'][0]))
        with self.assertRaisesRegex(ValueError, 'frame IDs'):
            self.join()

    def test_wrong_video_times_rejected(self):
        self.features['data']['frames'][0]['t'] = 1.
        with self.assertRaisesRegex(ValueError, 'times'):
            self.join()

    def test_wrong_video_hash_rejected(self):
        self.features['info']['clip_video_sha256'] = 'different'
        with self.assertRaisesRegex(ValueError, 'video bytes'):
            self.join()


class TrackingAdapter(unittest.TestCase):
    def setUp(self):
        import cv2
        import numpy as np
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.video = self.root / 'clip.mp4'
        writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*'mp4v'), 12., (32, 24))
        for _ in range(2):
            writer.write(np.zeros((24, 32, 3), dtype=np.uint8))
        writer.release()
        self.trajectory = self.root / 'clip.json'
        self.source = {'id': 7, 'frame_width': 32, 'frame_height': 24, 'fps': .5,
            'meta': {'clip_video_sha256': geometry.sha(self.video)}, 'frames': [
                {'frame_index': 0, 't': 100., 'bbox': [3, 3, 15, 15], 'center': [9, 9], 'keypoints': None},
                {'frame_index': 1, 't': 200., 'bbox': None, 'center': None, 'keypoints': None}]}
        geometry.save(self.trajectory, self.source)

    def adapt(self, loader=None):
        return geometry.adapt_trajectory(self.video, self.trajectory, self.root / 'adapted',
                                         loader or (lambda *_: [None, None]))

    def test_video_timing_normalized_without_inference_and_original_times_retained(self):
        path = self.adapt()
        source = geometry.load(path)
        self.assertEqual([r['t'] for r in source['frames']], [0, 1 / 12])
        self.assertEqual([r['original_t'] for r in source['frames']], [100, 200])
        detections = geometry.load(path.parent / 'detections.json')
        self.assertFalse(detections['metadata']['yolo_rerun'])
        self.assertEqual(detections['frames'][1]['detections'], [])
        self.assertIsNone(detections['frames'][0]['detections'][0]['confidence'])

    def test_cached_adapter_does_not_decode_or_load_keypoints_again(self):
        path = self.adapt()
        detections = path.parent / 'detections.json'
        timestamp = detections.stat().st_mtime_ns
        again = self.adapt(Mock(side_effect=AssertionError('Keypoints reloaded')))
        self.assertEqual(again, path)
        self.assertEqual(detections.stat().st_mtime_ns, timestamp)
        self.assertFalse((path.parent / 'yolo_tracking.mp4').exists())
        self.assertFalse((path.parent / 'yolo_frames').exists())

    def test_mismatched_dimensions_rejected(self):
        self.source['frame_width'] = 640
        geometry.save(self.trajectory, self.source)
        with self.assertRaisesRegex(ValueError, 'coordinates'):
            self.adapt()

    def test_partial_track_timeline_rejected(self):
        self.source['frames'].pop()
        geometry.save(self.trajectory, self.source)
        with self.assertRaisesRegex(ValueError, 'frame counts'):
            self.adapt()

    def test_wrong_clip_hash_rejected(self):
        self.source['meta']['clip_video_sha256'] = 'original_before_undistortion'
        geometry.save(self.trajectory, self.source)
        with self.assertRaisesRegex(ValueError, 'hash'):
            self.adapt()


class TrackerClock(unittest.TestCase):
    def test_runner_passes_paths_and_device_to_existing_collector(self):
        collector = Mock(processed_records=[{'video': '/saved/clip.mp4'}])
        with patch.object(video_processor, 'LivePoseCollector', return_value=collector) as factory:
            result = video_processor.run(source_dir='inputs', output_root='outputs',
                processed_manifest='outputs/clips.json', device='cpu', videos=['inputs/a.mp4'])
        cfg = factory.call_args.args[0]
        self.assertEqual(cfg.source_dir, 'inputs')
        self.assertEqual(cfg.output_root, 'outputs')
        self.assertEqual(cfg.processed_manifest, 'outputs/clips.json')
        self.assertEqual(cfg.source_videos, ['inputs/a.mp4'])
        self.assertEqual(result, [{'video': '/saved/clip.mp4'}])
        collector.run.assert_called_once_with(on_progress=None, failures=None, fail_fast=False)

    def test_whole_video_is_read_frame_by_frame_with_video_frame_indices(self):
        import cv2
        tracker = object.__new__(video_processor.LivePoseCollector)
        tracker.cfg = SimpleNamespace(min_duration_s=.5)
        tracker.source_clip_counts = {}
        tracker.active = {}
        tracker.finished = []
        cap = Mock()
        cap.isOpened.return_value = True
        cap.get.side_effect = lambda code: {cv2.CAP_PROP_FRAME_WIDTH: 640, cv2.CAP_PROP_FRAME_HEIGHT: 480,
                                          cv2.CAP_PROP_FPS: 12, cv2.CAP_PROP_FRAME_COUNT: 3}[code]
        cap.read.side_effect = [(True, object()) for _ in range(3)] + [(False, None)]
        tracker.cv2 = SimpleNamespace(VideoCapture=Mock(return_value=cap), CAP_PROP_FRAME_WIDTH=cv2.CAP_PROP_FRAME_WIDTH,
                                      CAP_PROP_FRAME_HEIGHT=cv2.CAP_PROP_FRAME_HEIGHT, CAP_PROP_FPS=cv2.CAP_PROP_FPS,
                                      CAP_PROP_FRAME_COUNT=cv2.CAP_PROP_FRAME_COUNT)
        indices = []
        tracker._process_frame = lambda frame, index: indices.append(index)
        with patch('builtins.print'):
            tracker._run_source(Path('clip.mp4'))
        self.assertEqual(indices, [0, 1, 2])  # the time of a frame is index / fps, never the processing time
        self.assertEqual(tracker.fps, 12.)
        self.assertEqual(tracker.min_frames, 6)
        cap.release.assert_called_once()


if __name__ == '__main__':
    unittest.main()


class CountPeopleTests(unittest.TestCase):
    def test_several_people_in_one_video_give_more_clips_than_videos(self):
        records = [{'video': Path('a.mp4')}, {'video': Path('a.mp4')}, {'video': Path('a.mp4')}, {'video': Path('b.mp4')}]
        counts = pipeline.count_people(records, videos_found=5, videos_tracked=5)
        self.assertEqual(counts, {'videos_found': 5, 'videos_tracked': 5, 'videos_with_people': 2,
                                  'people_tracked': 4, 'videos_with_several_people': 1,
                                  'most_people_in_one_video': 3})

    def test_no_records(self):
        self.assertEqual(pipeline.count_people([])['people_tracked'], 0)