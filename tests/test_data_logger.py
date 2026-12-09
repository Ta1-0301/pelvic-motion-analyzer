import csv
import json
from pathlib import Path
import tempfile
import unittest

from data_logger import COLUMNS, DataLogger
from pelvis_analyzer import PelvisMeasurement
from test_pelvis_analyzer import point


class LoggerTests(unittest.TestCase):
    def test_missing_values_clocks_stats_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            logger = DataLogger(tmp)
            logger.start({"timestamp_domain": "host_monotonic_acquisition_ms"})
            logger.log(10000, PelvisMeasurement(10, 9, point(.3, .5), point(.7, .6)), 1000, 500, 30)
            logger.log(10033.5, PelvisMeasurement(left=point(.3, .5, visibility=.1)), 1000, 500, 29)
            self.assertEqual(logger.mean, 10)
            self.assertEqual(logger.maximum, 10)
            self.assertAlmostEqual(logger.elapsed_s, .0335)
            logger.event("pause", True)
            path = logger.stop()
            with path.open(newline="", encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(reader.fieldnames, list(COLUMNS))
                rows = list(reader)
            self.assertEqual(rows[0]["left_hip_x"], "300.0")
            self.assertEqual(rows[0]["timestamp_ms"], "0")
            self.assertEqual(rows[1]["timestamp_ms"], "33.5")
            for field in ("pelvic_angle_raw_deg", "pelvic_angle_smoothed_deg", "left_hip_x", "right_hip_y"):
                self.assertEqual(rows[1][field], "")
            self.assertEqual(rows[1]["detection_valid"], "0")
            metadata = json.loads(path.with_suffix('.json').read_text(encoding="utf-8"))
            self.assertEqual(metadata["valid_rows"], 1)
            self.assertEqual(metadata["events"][0]["event"], "pause")
            self.assertEqual(metadata["first_frame_source_timestamp_ms"], 10000)
            self.assertIn("clock_anchor", metadata)

    def test_zero_is_saved_as_valid_and_names_are_unique(self):
        with tempfile.TemporaryDirectory() as tmp:
            logger = DataLogger(tmp)
            paths = []
            for _ in range(2):
                logger.start({})
                logger.log(0, PelvisMeasurement(0.0, 0.0), 100, 100, 30)
                paths.append(logger.stop())
            self.assertNotEqual(paths[0], paths[1])
            self.assertTrue(all(path.is_file() for path in paths))
            self.assertEqual(logger.mean, 0)

    def test_backwards_timestamp_rejected_and_reset_requires_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            logger = DataLogger(tmp)
            try:
                logger.start({})
                logger.log(100, PelvisMeasurement(), 100, 100, 30)
                logger.log(200, PelvisMeasurement(), 100, 100, 30)
                with self.assertRaises(ValueError):
                    logger.log(150, PelvisMeasurement(), 100, 100, 30)
                with self.assertRaises(RuntimeError):
                    logger.reset()
            finally:
                logger.stop()
            logger.reset()
            self.assertIsNone(logger.mean)
            self.assertEqual(logger.rows, 0)


if __name__ == '__main__':
    unittest.main()
