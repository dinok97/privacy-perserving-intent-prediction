"""Regression tests for partial 3D geometry exports."""
import csv
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geometry3d import door_distance_3d as distances
from geometry3d import pipeline_geometry as geometry


class PartialGeometryExport(unittest.TestCase):
    def run_geometry(self, *, cropped_doors, ground_contacts):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        background = root / 'background'
        tracking = root / 'tracking'
        output = root / 'output'
        background.mkdir()
        tracking.mkdir()
        video = root / 'clip.mp4'
        video.write_bytes(b'synthetic source, used only for provenance')
        video_hash = distances.sha(video)

        height, width = 36, 48
        y, x = np.indices((height, width))
        xyz = np.stack(((x - width / 2) / 16, np.ones_like(x), 1 + y / 16), axis=-1)
        labels = np.where(y >= 19, 1, 0)
        instances = np.zeros_like(labels)
        objects = []
        top = 0 if cropped_doors else 3
        for instance, left, upper, panel_width, panel_height in (
                (10, 2, 6, 4, 3), (11, 9, top, 13, 15), (12, 29, top, 12, 15)):
            right, lower = left + panel_width, upper + panel_height
            panel = (left <= x) & (x < right) & (upper <= y) & (y < lower)
            labels[panel] = 3
            instances[panel] = instance
            xyz[panel, 1] = y[panel] / 16
            xyz[panel, 2] = 3
            objects.append({'instance_id': instance, 'label': 'door',
                            'polygon': [[left, upper], [right - 1, upper],
                                        [right - 1, lower - 1], [left, lower - 1]]})
        intrinsic = np.array([[42, 0, (width - 1) / 2], [0, 42, (height - 1) / 2], [0, 0, 1]])
        np.savez(background / 'segmented_background.npz', depth=xyz[..., 2], class_id=labels,
                 xyz_camera=xyz, stable_mask=np.ones_like(labels, dtype=bool), instance_id=instances,
                 intrinsic=intrinsic, reference_extrinsic=np.eye(4)[:3])
        distances.dump(background / 'metadata.json', {'source_video_sha256': video_hash})
        distances.dump(background / 'aligned_scene.json', {'objects': objects})

        frames = []
        for index in range(2):
            bottom = 25 + index if ground_contacts else height - 1
            frames.append({'frame_index': index, 't': index / 10, 'detections': [
                {'track_id': 1, 'bbox': [20, 8, 26, bottom], 'center': [23, (8 + bottom) / 2]}]})
        distances.dump(tracking / 'detections.json', {'metadata': {
            'source_video': video.name, 'source_video_sha256': video_hash, 'frame_width': width,
            'frame_height': height, 'frame_count': 2, 'fps': 10, 'track_ids': [1],
            'track_frame_counts': {'1': 2}}, 'frames': frames})
        with patch.object(distances, 'get_plotlyjs', return_value='/* test bundle */'), redirect_stdout(io.StringIO()):
            summary = distances.main(['--background', str(background), '--tracking', str(tracking),
                                      '--output', str(output), '--video', str(video)])
        return output, summary, geometry.load(output / 'trajectory_3d.json')

    def test_cropped_doors_keep_model_distances_and_skip_unsupported_panel(self):
        output, summary, trajectory = self.run_geometry(cropped_doors=True, ground_contacts=True)
        self.assertEqual(summary['valid_3d_primary_frames'], 2)
        self.assertEqual(summary['door_count_segmented'], 3)
        self.assertEqual(summary['door_count_reconstructed'], 2)
        self.assertEqual(summary['skipped_doors'], [{
            'id': 'door_10', 'name': 'Door 10', 'segmentation_instance_id': 10,
            'stable_support_points': 12, 'reason': 'insufficient_stable_3d_support'}])
        calibration = summary['estimated_metric_calibration']
        self.assertEqual(calibration['status'], 'unavailable_no_uncropped_door')
        self.assertIsNone(calibration['metres_per_model_unit'])
        last = trajectory['frames'][-1]
        self.assertIsNone(last['distances']['door_10'])
        self.assertIsNone(last['closure_rates']['door_10'])
        for door_id in ('door_11', 'door_12'):
            self.assertGreater(last['distances'][door_id], 0)
            self.assertIsNotNone(last['closure_rates'][door_id])
            self.assertIsNone(last['distances_estimated_m'][door_id])
        self.assertIsNone(last['point_ground_estimated_m'])
        self.assertIsNone(summary['distance_summary_estimated_metres']['door_11']['minimum'])
        with (output / 'distances.csv').open(newline='', encoding='utf-8') as stream:
            row = next(csv.DictReader(stream))
        self.assertEqual(row['distance_3d_door_10'], '')
        self.assertNotEqual(row['distance_3d_door_11'], '')
        self.assertEqual(row['distance_3d_door_11_estimated_m'], '')
        self.assertTrue((output / 'trajectory_3d_preview.png').is_file())
        self.assertFalse((output / 'trajectory_3d_preview_estimated_metres.png').exists())
        self.assertIn('id="measurement-units" disabled', (output / 'viewer.html').read_text(encoding='utf-8'))

        features = {'info': {}, 'data': {'frames': [{'frame_index': i, 't': i / 10} for i in range(2)],
                                         'scene_summary': {}}}
        joined = geometry.join_geometry(features, {'id': 1}, trajectory, summary)
        scene = joined['data']['scene_summary']['geometry_3d']
        self.assertFalse(scene['metric_scale_is_assumed'])
        self.assertEqual(scene['valid_frames'], 2)

    def test_empty_3d_track_preserves_2d_rows_and_calibration(self):
        output, summary, trajectory = self.run_geometry(cropped_doors=False, ground_contacts=False)
        self.assertEqual(summary['valid_3d_primary_frames'], 0)
        self.assertIsNone(summary['first_valid_frame'])
        self.assertIsNone(summary['last_valid_frame'])
        self.assertIsNone(summary['maximum_ground_point_reprojection_error_pixels'])
        self.assertGreater(summary['estimated_metric_calibration']['metres_per_model_unit'], 0)
        self.assertTrue((output / 'floor_fit_validation.png').is_file())
        self.assertTrue((output / 'viewer.html').is_file())
        self.assertEqual(summary['total_frames'], len(trajectory['frames']))
        for row in trajectory['frames']:
            self.assertTrue(row['detected'])
            self.assertFalse(row['valid_3d'])
            self.assertIsNotNone(row['distance_2d_main_bbox_norm'])
            self.assertTrue(all(value is None for value in row['distances'].values()))
            self.assertTrue(all(value is None for value in row['distances_estimated_m'].values()))
