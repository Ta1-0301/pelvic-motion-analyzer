import unittest
from unittest.mock import Mock, patch

import numpy as np

from camera import CaptureError, open_camera


class CameraTests(unittest.TestCase):
    def test_auto_fallback_and_release_failed_device(self):
        failed = Mock()
        failed.isOpened.return_value = True
        failed.read.return_value = (False, None)
        success = Mock()
        image = np.zeros((240, 320, 3), np.uint8)
        success.isOpened.return_value = True
        success.read.return_value = (True, image)
        with patch("camera.backend_choices", return_value=[("dshow", 700), ("msmf", 1400)]), \
             patch("camera.cv2.VideoCapture", side_effect=[failed, success]):
            cap, result, stamp, backend = open_camera(1, "auto", 320, 240)
        self.assertIs(cap, success)
        self.assertIs(result, image)
        self.assertEqual(backend, "msmf")
        self.assertGreater(stamp, 0)
        failed.release.assert_called_once()
        success.release.assert_not_called()

    def test_unavailable_camera_has_actionable_error(self):
        cap = Mock()
        cap.isOpened.return_value = False
        with patch("camera.backend_choices", return_value=[("dshow", 700)]), \
             patch("camera.cv2.VideoCapture", return_value=cap):
            with self.assertRaisesRegex(CaptureError, "USB > Webcam"):
                open_camera(9, "dshow", 320, 240)
        cap.release.assert_called_once()


if __name__ == '__main__':
    unittest.main()
