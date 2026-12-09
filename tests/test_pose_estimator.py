import unittest
from unittest.mock import Mock

import numpy as np

from pose_estimator import DEFAULT_MODEL, PoseEstimator


class EstimatorTests(unittest.TestCase):
    def test_inference_errors_are_missing_and_timestamps_increase(self):
        # Construct without a model to test error handling independently of download.
        estimator = PoseEstimator.__new__(PoseEstimator)
        estimator.processing_width = 320
        estimator._landmarker = Mock()
        estimator._landmarker.detect_for_video.side_effect = RuntimeError("simulated inference error")
        estimator._last_timestamp = -1
        estimator._origin_ms = None
        estimator.last_error = None
        estimator._last_reported_error = None
        frame = np.zeros((240, 320, 3), np.uint8)
        for stamp in (100, 100.1, 100.2):
            self.assertIsNone(estimator.estimate(frame, stamp))
        stamps = [call.args[1] for call in estimator._landmarker.detect_for_video.call_args_list]
        self.assertEqual(stamps, [0, 1, 2])
        self.assertIn("simulated", estimator.last_error)
        estimator.close()
        estimator._landmarker.close.assert_called_once()

    @unittest.skipUnless(DEFAULT_MODEL.is_file(), "Download official model to enable real inference smoke test")
    def test_real_tasks_model_on_blank_frame(self):
        estimator = PoseEstimator()
        try:
            self.assertIsNone(estimator.estimate(np.zeros((480, 640, 3), np.uint8), 0))
            self.assertIsNone(estimator.last_error)
        finally:
            estimator.close()


if __name__ == '__main__':
    unittest.main()
