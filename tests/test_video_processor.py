from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from src import video_processor as video


class FakeEstimator:
    def __init__(self, error_at=None):
        self.timestamps = []
        self.images = []
        self.last_error = None
        self.error_at = error_at

    def estimate(self, image, timestamp_ms):
        self.timestamps.append(timestamp_ms)
        self.images.append(image.copy())
        self.last_error = "Low pose quality" if timestamp_ms == self.error_at else None
        return [object()]  # Even with landmarks, a frame flagged as bad is unusable.


def mock_capture(timestamps, fps=10, frame_count=None):
    capture = Mock()
    capture.isOpened.return_value = True
    image = np.zeros((24, 32, 3), dtype=np.uint8)
    capture.read.side_effect = [(True, image)] * len(timestamps) + [(False, None)]
    capture.grab.side_effect = [True] * len(timestamps) + [False]
    metadata = {
        cv2.CAP_PROP_FPS: fps,
        cv2.CAP_PROP_FRAME_WIDTH: 32,
        cv2.CAP_PROP_FRAME_HEIGHT: 24,
        cv2.CAP_PROP_FRAME_COUNT: len(timestamps) if frame_count is None else frame_count,
    }
    pts = iter(timestamps)
    capture.get.side_effect = lambda prop: next(pts) if prop == cv2.CAP_PROP_POS_MSEC else metadata[prop]
    return capture


class VideoProcessorTests(unittest.TestCase):
    def test_synthetic_mp4_metadata_and_touching_intervals(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "clip.mp4"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
            try:
                if not writer.isOpened():
                    self.skipTest("OpenCV has no MP4 encoder")
                for level in range(10):
                    writer.write(np.full((48, 64, 3), level * 20, dtype=np.uint8))
            finally:
                writer.release()

            info = video.inspect_video(path)
            self.assertEqual(info, video.VideoInfo(10, 64, 48, 1, 10))
            estimator = FakeEstimator()
            progress = []
            result = video.process_video(path, {"second": (0.4, 0.6), "first": (0.2, 0.4)}, estimator, progress.append)
            self.assertEqual([f.frame_id for f in result.segments["first"]], [2, 3])
            self.assertEqual([f.frame_id for f in result.segments["second"]], [4, 5])
            np.testing.assert_allclose(estimator.timestamps, [200, 300, 400, 500])
            self.assertEqual(progress, sorted(progress))
            self.assertEqual((progress[0], progress[-1]), (0.0, 1.0))
            frame = result.segments["second"][0]
            self.assertEqual((frame.width, frame.height), (64, 48))
            self.assertIsNone(frame.image)
            np.testing.assert_array_equal(video.fetch_frame(path, frame.frame_id), estimator.images[2])
            with self.assertRaisesRegex(ValueError, "no decodable frame"):
                video.fetch_frame(path, 10)

    def test_missing_timestamps_use_one_nominal_time_basis_and_keep_quality_error(self):
        captures = [mock_capture([0] * 6), mock_capture([0] * 6)]
        estimator = FakeEstimator(error_at=100)
        with patch.object(video.cv2, "VideoCapture", side_effect=captures):
            result = video.process_video("clip.mp4", {"pose": (0.05, 0.5)}, estimator)
        self.assertEqual(estimator.timestamps, [100, 200, 300, 400])
        frames = result.segments["pose"]
        self.assertEqual([f.frame_id for f in frames], [1, 2, 3, 4])
        self.assertEqual([f.timestamp_s for f in frames], [0.1, 0.2, 0.3, 0.4])
        self.assertEqual(frames[0].error, "Low pose quality")
        self.assertIsNone(frames[0].landmarks)
        self.assertIsNone(frames[1].error)
        self.assertTrue(any("fallback" in warning for warning in result.warnings))
        for capture in captures:
            capture.release.assert_called_once_with()

    def test_mixed_bad_timestamps_are_rejected_before_inference(self):
        capture = mock_capture([0, 50, 50, 150])
        estimator = FakeEstimator()
        with patch.object(video.cv2, "VideoCapture", return_value=capture):
            with self.assertRaisesRegex(ValueError, "nonmonotonic.*CFR"):
                video.process_video("clip.mp4", {"pose": (0, 0.18)}, estimator)
        self.assertFalse(estimator.timestamps)
        capture.release.assert_called_once_with()

    def test_vfr_warning_without_fallback(self):
        captures = [mock_capture([500, 570, 710]), mock_capture([500, 570, 710])]
        with patch.object(video.cv2, "VideoCapture", side_effect=captures):
            result = video.process_video("clip.mp4", {"pose": (0, 0.3)}, FakeEstimator())
        self.assertEqual([f.timestamp_s for f in result.segments["pose"]], [0, 0.07, 0.21])
        self.assertTrue(any("VFR" in warning for warning in result.warnings))
        self.assertFalse(any("fallback" in warning for warning in result.warnings))

    def test_reference_video_rejects_known_vfr_or_nominal_duration_mismatch(self):
        for stamps, count in (([500, 570, 710], 3), ([0, 100, 200, 300], 3)):
            with self.subTest(stamps=stamps):
                capture = mock_capture(stamps, frame_count=count)
                estimator = FakeEstimator()
                with patch.object(video.cv2, 'VideoCapture', return_value=capture):
                    with self.assertRaisesRegex(ValueError, 'CFR'):
                        video.process_video('clip.mp4', {'run': (0, .3)}, estimator, require_constant_rate=True)
                self.assertFalse(estimator.timestamps)
                capture.release.assert_called_once_with()

    def test_missing_pose_keeps_the_decoded_sample_and_warns(self):
        captures = [mock_capture([0]), mock_capture([0])]
        estimator = Mock(spec=["estimate"])
        estimator.estimate.return_value = None
        with patch.object(video.cv2, "VideoCapture", side_effect=captures):
            result = video.process_video("clip.mp4", {"pose": (0, 0.1)}, estimator)
        frame, = result.segments["pose"]
        self.assertEqual(frame.frame_id, 0)
        self.assertIsNone(frame.landmarks)
        self.assertIsNone(frame.error)
        self.assertTrue(any("no usable pose" in warning for warning in result.warnings))

    def test_truncated_selected_interval_is_rejected(self):
        capture = mock_capture([0, 100], frame_count=4)
        with patch.object(video.cv2, "VideoCapture", return_value=capture):
            with self.assertRaisesRegex(ValueError, "fully covered"):
                video.process_video("clip.mp4", {"pose": (0, 0.3)}, FakeEstimator())
        capture.release.assert_called_once_with()

    def test_invalid_intervals_raise_before_decoding(self):
        for intervals in (
            {}, {"pose": (-0.1, 0.2)}, {"pose": (0.1, 0.1)}, {"pose": (0.2, 0.1)},
            {"pose": (0, 2)}, {"pose": (0, float("nan"))}, {"pose": (0,)},
            {"first": (0, 0.2), "second": (0.1, 0.3)},
        ):
            with self.subTest(intervals=intervals):
                capture = mock_capture([0, 100, 200, 300])
                with patch.object(video.cv2, "VideoCapture", return_value=capture):
                    with self.assertRaisesRegex(ValueError, "[Ii]nterval"):
                        video.process_video("clip.mp4", intervals, FakeEstimator())
                capture.read.assert_not_called()
                capture.release.assert_called_once_with()

    def test_interval_between_frames_is_rejected(self):
        capture = mock_capture([0, 100, 200])
        with patch.object(video.cv2, "VideoCapture", return_value=capture):
            with self.assertRaisesRegex(ValueError, "Interval 'gap' contains no decoded frames"):
                video.process_video("clip.mp4", {"gap": (0.02, 0.08), "pose": (0.1, 0.2)}, FakeEstimator())
        capture.release.assert_called_once_with()

    def test_missing_video(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "missing.mp4"
            with self.assertRaisesRegex(ValueError, "Cannot open video"):
                video.inspect_video(path)
            with self.assertRaisesRegex(ValueError, "Cannot open video"):
                video.process_video(path, {"pose": (0, 1)}, FakeEstimator())

    def test_no_decoded_frames_despite_metadata(self):
        for action in (video.inspect_video, lambda path: video.process_video(path, {"pose": (0, 0.1)}, FakeEstimator())):
            capture = mock_capture([], frame_count=1)
            with patch.object(video.cv2, "VideoCapture", return_value=capture):
                with self.assertRaisesRegex(ValueError, "no decodable frames"):
                    action("clip.mp4")
            capture.release.assert_called_once_with()

    def test_work_limits_raise_and_release(self):
        cases = (
            ("MAX_DURATION_S", 0.1, "duration limit", 0),
            ("MAX_DECODED_FRAMES", 1, "decode limit", 0),
            ("MAX_INFERENCE_FRAMES", 1, "inference limit", 0),
        )
        for limit, value, message, calls in cases:
            with self.subTest(limit=limit):
                capture = mock_capture([0, 100, 200])
                estimator = FakeEstimator()
                with patch.object(video, limit, value), patch.object(video.cv2, "VideoCapture", return_value=capture):
                    with self.assertRaisesRegex(ValueError, message):
                        video.process_video("clip.mp4", {"pose": (0, 0.3)}, estimator)
                self.assertEqual(len(estimator.timestamps), calls)
                capture.release.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
