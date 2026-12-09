import csv
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from compare_sessions import compare, export
from form_analyzer import FormAnalyzer
from form_visualizer import FormVisualizer
from session_logger import SessionLogger, safe_id
from test_form_analyzer import pose, point


class SessionTests(unittest.TestCase):
    def config(self, mode='front', **extra):
        return dict(participant_id='P001', trial_group_id='trial_001', session_name='test', view_mode=mode,
                    treadmill_speed_kmh=10, camera_side='left', notes='test note', **extra)

    def test_two_modes_separate_sessions_and_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            logger = SessionLogger(tmp)
            paths = []
            for mode in ('front', 'side', 'front'):
                analyzer = FormAnalyzer(mode)
                logger.start(self.config(mode))
                value = analyzer.analyze(pose(), 1000, 500, 1000)
                logger.log(1000, value, 1000, 500, 30)
                logger.mark_step()
                logger.log(1033, analyzer.analyze(None, 1000, 500, 1033), 1000, 500, 30)
                paths.append(logger.stop())
            self.assertEqual(len(set(paths)), 3)
            for path in paths:
                with (path/'metrics.csv').open(encoding='utf-8', newline='') as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), 2)
                self.assertEqual(rows[0]['timestamp_ms'], '0')
                self.assertEqual(rows[1]['timestamp_ms'], '33')
                primary = 'pelvic_obliquity_abs_deg' if 'front' in path.parts else 'trunk_lean_deg'
                self.assertEqual(rows[1][primary], 'NaN')
                with (path/'landmarks.csv').open(encoding='utf-8', newline='') as f:
                    landmarks = list(csv.DictReader(f))
                self.assertEqual(len(landmarks), 66)
                self.assertEqual(landmarks[0]['landmark_index'], '0')
                self.assertEqual(landmarks[33]['x'], 'NaN')
                self.assertFalse((path/'source.avi').exists())
                metadata = json.loads((path/'metadata.json').read_text(encoding='utf-8'))
                self.assertEqual(metadata['rows'], 2)
                self.assertIn('clock_anchor', metadata)
            results = compare(tmp, 'P001', 'trial_001')
            self.assertEqual(len({row['session_id'] for row in results}), 3)
            for row in results:
                if row['view_mode'] == 'front':
                    self.assertNotEqual(row['metric'], 'trunk_lean_deg')
                self.assertEqual(row['unit'], 'deg' if row['metric'].endswith('_deg') else 'normalized')
            output = export(results, Path(tmp)/'comparison.csv')
            self.assertTrue(output.is_file())
            with self.assertRaises(FileExistsError):
                export(results, output)

    def test_reject_mode_mix_and_path_traversal(self):
        for identifier in ('../P1', 'A/B', '..', 'C:\\test', ''):
            with self.assertRaises(ValueError):
                safe_id(identifier)
        with tempfile.TemporaryDirectory() as tmp:
            logger = SessionLogger(tmp)
            logger.start(self.config())
            try:
                with self.assertRaises(ValueError):
                    logger.log(0, FormAnalyzer('side').analyze(pose(), 1000, 500, 0), 1000, 500, 30)
            finally:
                logger.stop()

    def test_video_opt_in_and_statistics(self):
        with tempfile.TemporaryDirectory() as tmp:
            logger = SessionLogger(tmp)
            logger.start(self.config(save_video=True, nominal_source_fps=30))
            analyzer = FormAnalyzer()
            p = pose()
            for stamp, y in ((0, .4), (33, .45), (66, .35)):
                p[24] = point(.6, y)
                logger.log(stamp, analyzer.analyze(p, 320, 240, stamp), 320, 240, 30,
                           np.zeros((240, 320, 3), np.uint8))
            self.assertGreater(logger.stats['pelvic_obliquity_abs_deg'].rom, 0)
            self.assertGreater(logger.left_drop.mean, 0)
            self.assertGreater(logger.right_drop.mean, 0)
            path = logger.stop()
            self.assertGreater((path/'source.avi').stat().st_size, 0)

    def test_display_mirror_does_not_change_anatomical_labels_or_metrics(self):
        p = pose()
        value = FormAnalyzer('side').analyze(p, 320, 240, 0)
        raw = dict(value.raw)
        original_left = value.landmarks[23]
        ui = FormVisualizer(mode='side')
        image = np.zeros((240, 320, 3), np.uint8)
        a = ui._overlay(image, value, False)
        b = ui._overlay(image, value, True)
        self.assertEqual(a.shape, b.shape)
        self.assertIs(value.landmarks[23], original_left)
        for key, expected in raw.items():
            if math.isnan(expected):
                self.assertTrue(math.isnan(value.raw[key]))
            else:
                self.assertEqual(value.raw[key], expected)
        self.assertEqual(ui.graph_metric, 'trunk_lean_deg')
        for _ in range(3):
            ui.cycle_graph()
        self.assertEqual(ui.graph_metric, 'hip_center_y')


if __name__ == '__main__':
    unittest.main()
