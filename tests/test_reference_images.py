from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from PIL import Image

from pose_estimator import Landmark
from src.reference_images import BLUR_THRESHOLD, ImagePoseEstimator, blur_score, decode_photo


def encode(image, format, **options):
    stream = BytesIO()
    image.save(stream, format=format, **options)
    return stream.getvalue()


class DecodePhotoTests(unittest.TestCase):
    def test_exif_rotation_bgr_and_original_offset(self):
        image = Image.new("RGB", (80, 40), (255, 0, 0))
        image.paste((0, 0, 255), (0, 20, 80, 40))
        exif = image.getexif()
        exif[0x0112] = 6  # Rotate 90 degrees clockwise.
        exif[0x8769] = {0x9003: "2025:04:03 17:28:01", 0x9011: "+05:30"}

        photo = decode_photo(encode(image, "JPEG", exif=exif))

        self.assertEqual(photo.suffix, ".jpg")
        self.assertEqual(photo.captured_at, "2025-04-03T17:28:01+05:30")
        self.assertEqual(photo.image.shape, (80, 40, 3))
        self.assertEqual(photo.image.dtype, np.uint8)
        np.testing.assert_allclose(photo.image[40, 5], [255, 0, 0], atol=4)
        np.testing.assert_allclose(photo.image[40, 35], [0, 0, 255], atol=4)

    def test_offset_must_be_valid_and_match_original_date(self):
        image = Image.new("RGB", (10, 10))
        exif = image.getexif()
        for tag, offset in ((0x9010, "+01:00"), (0x9011, "-03:60")):
            with self.subTest(tag=tag, offset=offset):
                exif[0x8769] = {0x9003: "2025:04:03 17:28:01", tag: offset}
                self.assertIsNone(decode_photo(encode(image, "PNG", exif=exif)).captured_at)

    def test_format_and_redecode_saved_original_bytes(self):
        image = Image.new("RGB", (16, 10), (217, 92, 15))
        with TemporaryDirectory() as directory:
            for format, suffix in (("JPEG", ".jpg"), ("PNG", ".png"), ("WEBP", ".webp")):
                with self.subTest(format=format):
                    data = encode(image, format)
                    photo = decode_photo(data)
                    self.assertEqual(photo.suffix, suffix)
                    self.assertIsNone(photo.captured_at)
                    path = Path(directory) / ("reference" + photo.suffix)
                    path.write_bytes(data)
                    saved = decode_photo(path.read_bytes())
                    self.assertEqual(saved.suffix, suffix)
                    np.testing.assert_array_equal(saved.image, photo.image)

    def test_rejects_malformed_unsupported_and_truncated_data(self):
        image = Image.new("RGB", (40, 30))
        for data in (b"", b"not an image", encode(image, "GIF"), encode(image, "JPEG")[:-10]):
            with self.subTest(header=data[:10]):
                with self.assertRaises(ValueError):
                    decode_photo(data)

    def test_rejects_multiframe_png_and_webp(self):
        image = Image.new("RGB", (8, 8), "red")
        second = Image.new("RGB", image.size, "blue")
        for format in ("PNG", "WEBP"):
            with self.subTest(format=format):
                data = encode(image, format, save_all=True, append_images=[second], duration=80)
                with self.assertRaisesRegex(ValueError, "one frame"):
                    decode_photo(data)

    def test_checks_encoded_size_side_and_pixel_limits(self):
        image = Image.new("RGB", (16, 10))
        data = encode(image, "PNG")
        for limit, value, message in (("MAX_PHOTO_BYTES", len(data) - 1, "limit"),
                                      ("MAX_PHOTO_SIDE", 15, "dimensions"),
                                      ("MAX_PHOTO_PIXELS", 159, "dimensions")):
            with self.subTest(limit=limit), patch(f"src.reference_images.{limit}", value):
                with self.assertRaisesRegex(ValueError, message):
                    decode_photo(data)

    def test_checks_webp_size_before_pillow_open(self):
        image = Image.new("RGB", (16, 10))
        for options in ({}, {"lossless": True}, {"exif": b"Exif\x00\x00test"}):
            with self.subTest(options=options):
                data = encode(image, "WEBP", **options)
                with (patch("src.reference_images.MAX_PHOTO_SIDE", 15),
                      patch("src.reference_images.Image.open") as open_image):
                    with self.assertRaisesRegex(ValueError, "dimensions"):
                        decode_photo(data)
                    open_image.assert_not_called()


class ImagePoseEstimatorTests(unittest.TestCase):
    def test_image_mode_uses_detect_and_recovers_after_failure(self):
        point = Landmark(0.1, 0.2, -0.3, 0.9, 0.8)
        landmarker = Mock()
        landmarker.detect.side_effect = [SimpleNamespace(pose_landmarks=[[point]]),
                                         RuntimeError("inference failed"),
                                         SimpleNamespace(pose_landmarks=[])]
        with (TemporaryDirectory() as directory,
              patch("src.reference_images.vision.PoseLandmarker.create_from_options",
                    return_value=landmarker) as create):
            path = Path(directory) / "model.task"
            path.touch()
            estimator = ImagePoseEstimator(path, confidence=0.7, processing_width=4)
            frame = np.full((4, 8, 3), [15, 60, 240], dtype=np.uint8)
            try:
                self.assertEqual(create.call_args.args[0].running_mode.name, "IMAGE")
                self.assertEqual(create.call_args.args[0].min_pose_detection_confidence, 0.7)
                self.assertEqual(estimator.estimate(frame), [point])
                call = landmarker.detect.call_args
                self.assertEqual(len(call.args), 1)
                self.assertFalse(call.kwargs)
                rgb = np.broadcast_to([240, 60, 15], (2, 4, 3))
                np.testing.assert_array_equal(call.args[0].numpy_view(), rgb)
                self.assertIsNone(estimator.last_error)
                self.assertIsNone(estimator.estimate(frame))
                self.assertEqual(estimator.last_error, "inference failed")
                self.assertIsNone(estimator.estimate(frame))
                self.assertIsNone(estimator.last_error)
                landmarker.detect_for_video.assert_not_called()
            finally:
                estimator.close()
            landmarker.close.assert_called_once()


class BlurScoreTests(unittest.TestCase):
    def test_sharp_edges_score_higher_than_blurred_edges(self):
        stripes = np.tile((np.arange(640) // 8 % 2 * 255).astype(np.uint8), (48, 1))
        sharp = cv2.cvtColor(stripes, cv2.COLOR_GRAY2BGR)
        blurred = cv2.GaussianBlur(sharp, (31, 31), 7)
        self.assertGreater(blur_score(sharp), BLUR_THRESHOLD)
        self.assertLess(blur_score(blurred), BLUR_THRESHOLD)


if __name__ == "__main__":
    unittest.main()
