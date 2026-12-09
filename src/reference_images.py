"""Local decoding, pose estimation, and blur screening for baseline photos."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from io import BytesIO
from pathlib import Path
import re

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
from PIL import Image, ImageOps

from pose_estimator import DEFAULT_MODEL, MODEL_URL, Landmark

MAX_PHOTO_BYTES = 20 * 1024 * 1024
MAX_PHOTO_SIDE = 8192
MAX_PHOTO_PIXELS = 24_000_000
BLUR_THRESHOLD = 100.0
_SUFFIXES = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}


@dataclass(frozen=True)
class Photo:
    image: np.ndarray
    suffix: str
    captured_at: str | None


def _check_dimensions(width: int, height: int) -> None:
    if not (0 < width <= MAX_PHOTO_SIDE and 0 < height <= MAX_PHOTO_SIDE
            and width * height <= MAX_PHOTO_PIXELS):
        raise ValueError("Photo dimensions exceed the supported limit or are invalid.")


def _check_webp_canvas(data: bytes) -> None:
    # Pillow's WebP decoder can allocate a canvas during open(), before size
    # is available through Pillow. Preflight the three supported RIFF headers.
    if data[:4] != b"RIFF" or data[8:12] != b"WEBP":
        return
    chunk = data[12:16]
    if chunk == b"VP8X" and len(data) >= 30:
        size = (1 + int.from_bytes(data[24:27], "little"),
                1 + int.from_bytes(data[27:30], "little"))
    elif chunk == b"VP8 " and len(data) >= 30 and data[23:26] == b"\x9d\x01\x2a":
        size = (int.from_bytes(data[26:28], "little") & 0x3FFF,
                int.from_bytes(data[28:30], "little") & 0x3FFF)
    elif chunk == b"VP8L" and len(data) >= 25 and data[20] == 0x2F:
        bits = int.from_bytes(data[21:25], "little")
        size = (1 + (bits & 0x3FFF), 1 + ((bits >> 14) & 0x3FFF))
    else:
        raise ValueError("Invalid WebP header.")
    _check_dimensions(*size)


def _captured_at(image: Image.Image) -> str | None:
    exif = image.getexif()
    # DateTimeOriginal and OffsetTimeOriginal are normally in the EXIF IFD.
    original = exif.get_ifd(0x8769)
    for tags in (original, exif):
        date, offset = tags.get(0x9003), tags.get(0x9011)
        if not isinstance(date, str) or not isinstance(offset, str):
            continue
        if not re.fullmatch(r"[+-](?:[01][0-9]|2[0-3]):[0-5][0-9]", offset):
            continue
        try:
            return datetime.strptime(date + offset, "%Y:%m:%d %H:%M:%S%z").isoformat()
        except ValueError:
            continue
    return None


def decode_photo(data: bytes) -> Photo:
    """Decode original file bytes as an oriented BGR photo; raise ValueError on invalid input.

    Capture time is ISO 8601 only when EXIF supplies both a valid original
    date and its UTC offset. No timezone is assumed for a date without one.
    """
    if not 0 < len(data) <= MAX_PHOTO_BYTES:
        raise ValueError("Photo is empty or exceeds the 20 MiB limit.")
    _check_webp_canvas(data)
    try:
        with Image.open(BytesIO(data), formats=tuple(_SUFFIXES)) as image:
            suffix = _SUFFIXES.get(image.format)
            if suffix is None:
                raise ValueError("Photo must be a JPEG, PNG, or WebP image.")
            _check_dimensions(*image.size)
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("Photo must contain exactly one frame.")
            image.load()
            captured_at = _captured_at(image)
            ImageOps.exif_transpose(image, in_place=True)
            with image.convert("RGB") as rgb:
                bgr = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    except (OSError, SyntaxError, EOFError, Image.DecompressionBombError,
            Image.DecompressionBombWarning, cv2.error) as exc:
        raise ValueError("Could not decode photo as JPEG, PNG, or WebP.") from exc
    return Photo(bgr, suffix, captured_at)


class ImagePoseEstimator:
    """Synchronous MediaPipe Tasks IMAGE-mode estimator for independent photos."""

    def __init__(self, model_path=DEFAULT_MODEL, confidence=.5, processing_width=640):
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"Model not found: {path}\nRun: python main.py --download-model\n"
                f"Official download: {MODEL_URL}"
            )
        self.processing_width = processing_width
        self.last_error = None
        options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(path.resolve())),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=confidence,
            min_pose_presence_confidence=confidence,
            output_segmentation_masks=False,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)

    def estimate(self, bgr: np.ndarray) -> list[Landmark] | None:
        """Return normalized landmarks, or None; last_error distinguishes failures."""
        self.last_error = None
        try:
            height, width = bgr.shape[:2]
            if width > self.processing_width:
                size = (self.processing_width, max(1, round(height * self.processing_width / width)))
                bgr = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = self._landmarker.detect(image)
            if result.pose_landmarks:
                return [Landmark(p.x, p.y, p.z, p.visibility, p.presence)
                        for p in result.pose_landmarks[0]]
        except Exception as exc:
            self.last_error = str(exc) or type(exc).__name__
        return None

    def close(self) -> None:
        self._landmarker.close()


def blur_score(bgr: np.ndarray) -> float:
    """Return Laplacian variance in grayscale, with the long edge capped at 640 px.

    Scores below BLUR_THRESHOLD (100) can prompt a retake, but this heuristic
    is not definitive: texture, noise, lighting, and resolution affect it.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    longest = max(height, width)
    if longest > 640:
        size = (max(1, round(width * 640 / longest)), max(1, round(height * 640 / longest)))
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())
