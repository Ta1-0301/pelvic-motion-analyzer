"""Hardware-free tests: real OpenCV video I/O/UI rendering; fake pose predictions."""
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from camera import CaptureError, VideoSource, Frame
from main import arguments, run
from pose_estimator import Landmark


def write_video(path, frames=8):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 30, (320, 240))
    if not writer.isOpened():
        raise RuntimeError("MP4 video writer unavailable")
    try:
        for _ in range(frames):
            writer.write(np.zeros((240, 320, 3), np.uint8))
    finally:
        writer.release()


class FakeEstimator:
    last_error = None
    closed = False

    def __init__(self, *args):
        self.sequence = 0

    def estimate(self, frame, stamp):
        self.sequence += 1
        if self.sequence % 2 == 0:
            return None
        points = [Landmark(.5, .5, 0, 1, 1) for _ in range(33)]
        points[23] = Landmark(.3, .5, 0, 1, 1)
        points[24] = Landmark(.7, .55, 0, 1, 1)
        return points

    def close(self):
        FakeEstimator.closed = True


class PipelineTests(unittest.TestCase):
    def test_video_timestamp_and_eof(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.mp4"
            write_video(path)
            source = VideoSource(str(path))
            try:
                frames = [source.read() for _ in range(8)]
                self.assertTrue(all(f is not None for f in frames))
                self.assertTrue(all(b.timestamp_ms > a.timestamp_ms for a, b in zip(frames, frames[1:])))
                self.assertIsNone(source.read())
            finally:
                source.close()

    def test_missing_video_error(self):
        with self.assertRaises(CaptureError):
            VideoSource("__nonexistent_video__.mp4")

    def test_headless_pipeline_records_missing_and_renders_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "clip.mp4"
            write_video(path)
            args = arguments(["--video", str(path), "--headless", "--record", "--mirror",
                              "--output-dir", str(root / "csv"), "--snapshot", str(root / "ui.png")])
            FakeEstimator.closed = False
            with patch("main.PoseEstimator", FakeEstimator):
                self.assertEqual(run(args), 0)
            self.assertTrue(FakeEstimator.closed)
            csv_path, = (root / "csv").rglob("metrics.csv")
            with csv_path.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 8)
            self.assertEqual(sum(row["detection_valid"] == "1" for row in rows), 4)
            self.assertEqual(rows[1]["pelvic_obliquity_abs_deg"], "NaN")
            self.assertEqual(cv2.imread(str(root / "ui.png")).shape, (720, 1320, 3))

    def test_capture_failure_saves_and_releases_resources(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Mock(is_video=True, nominal_fps=30, backend='file', used_fallback=False)
            source.read.side_effect = [Frame(np.zeros((240, 320, 3), np.uint8), 1000, 30, 0),
                                       CaptureError('simulated disconnect')]
            args = arguments(['--video', 'dummy.mp4', '--headless', '--record', '--output-dir', tmp])
            with patch('main.PoseEstimator', FakeEstimator), patch('main.VideoSource', return_value=source):
                with self.assertRaisesRegex(CaptureError, 'disconnect'):
                    run(args)
            source.close.assert_called_once()
            csv_path, = Path(tmp).rglob('metrics.csv')
            with csv_path.open(newline='', encoding='utf-8') as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 1)
            self.assertIn('session_ended_utc', (csv_path.parent/'metadata.json').read_text(encoding='utf-8'))

    def test_mode_switch_and_recording_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / 'clip.mp4'
            write_video(path, frames=20)
            args = arguments(['--video', str(path), '--camera-side', 'left', '--output-dir', str(root/'csv')])
            keys = iter(map(ord, 'smsmgstq'))
            with patch('main.PoseEstimator', FakeEstimator), \
                 patch('main.cv2.namedWindow'), patch('main.cv2.resizeWindow'), \
                 patch('main.cv2.imshow'), patch('main.cv2.destroyAllWindows'), \
                 patch('main.cv2.getWindowProperty', return_value=1), \
                 patch('main.cv2.waitKey', side_effect=lambda _: next(keys)):
                self.assertEqual(run(args), 0)
            modes = []
            for csv_path in (root/'csv').rglob('metrics.csv'):
                with csv_path.open(newline='', encoding='utf-8') as stream:
                    rows = list(csv.DictReader(stream))
                mode = rows[0]['view_mode']
                self.assertTrue(all(row['view_mode'] == mode for row in rows))
                self.assertNotIn('trunk_lean_deg' if mode == 'front' else 'pelvic_obliquity_abs_deg', rows[0])
                modes.append(mode)
            self.assertCountEqual(modes, ['front', 'side'])

    def test_side_video_headless(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/'side.mp4'
            write_video(path)
            args = arguments(['--video', str(path), '--view-mode', 'side', '--camera-side', 'left',
                              '--headless', '--record', '--no-smoothing', '--max-frames', '4',
                              '--snapshot', str(root/'side.png'), '--output-dir', str(root/'csv')])
            with patch('main.PoseEstimator', FakeEstimator):
                self.assertEqual(run(args), 0)
            csv_path, = (root/'csv').rglob('metrics.csv')
            with csv_path.open(newline='', encoding='utf-8') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 4)
            self.assertEqual(rows[0]['trunk_lean_deg'], rows[0]['trunk_lean_deg_smoothed'])
            self.assertTrue((root/'side.png').is_file())

    def test_keyboard_controls_with_mock_gui(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "clip.mp4"
            write_video(path, frames=20)
            args = arguments(["--video", str(path), "--output-dir", str(root / "csv")])
            keys = iter(map(ord, "spfpsrsq"))  # start, pause, flip, resume, stop, reset, start, quit
            with patch("main.PoseEstimator", FakeEstimator), \
                 patch("main.cv2.namedWindow"), patch("main.cv2.resizeWindow"), \
                 patch("main.cv2.imshow"), patch("main.cv2.destroyAllWindows"), \
                 patch("main.cv2.getWindowProperty", return_value=1), \
                 patch("main.cv2.waitKey", side_effect=lambda _: next(keys)):
                self.assertEqual(run(args), 0)
            self.assertEqual(len(list((root / "csv").rglob("metrics.csv"))), 2)


if __name__ == '__main__':
    unittest.main()
