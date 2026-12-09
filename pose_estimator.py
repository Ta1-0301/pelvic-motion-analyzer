"""MediaPipe Pose Landmarker Tasks API, synchronous VIDEO mode for both sources."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
import urllib.request
import zipfile

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "models" / "pose_landmarker_lite.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)


def download_model(path: Path = DEFAULT_MODEL) -> Path:
    """Explicit opt-in download from Google's official model distribution."""
    path = Path(path)
    if path.exists():
        print(f"Model already exists: {path} (not overwritten)")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{time.time_ns()}.part")
    try:
        print(f"Downloading {MODEL_URL}")
        with urllib.request.urlopen(MODEL_URL, timeout=60) as response, temporary.open("xb") as out:
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
        if not zipfile.is_zipfile(temporary):
            raise ValueError("Downloaded file is not a valid MediaPipe task bundle")
        # rename on Windows does not overwrite an existing destination.
        temporary.rename(path)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Model saved: {path}")
    return path


@dataclass(frozen=True)
class Landmark:
    x: float
    y: float
    z: float
    visibility: float
    presence: float


class PoseEstimator:
    def __init__(self, model_path=DEFAULT_MODEL, confidence=0.5, processing_width=640, *, export_world=False):
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"Model not found: {path}\nRun: python main.py --download-model\n"
                f"Official download: {MODEL_URL}"
            )
        self.processing_width = processing_width
        self.export_world = export_world
        self.last_world_landmarks = None
        options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(path.resolve())),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=confidence,
            min_pose_presence_confidence=confidence,
            min_tracking_confidence=confidence,
            output_segmentation_masks=False,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._last_timestamp = -1
        self._origin_ms = None
        self.last_error = None
        self._last_reported_error = None

    def estimate(self, bgr, timestamp_ms: float) -> list[Landmark] | None:
        self.last_world_landmarks = None
        if self._origin_ms is None:
            self._origin_ms = timestamp_ms
        # MediaPipe VIDEO mode requires strictly increasing integer milliseconds.
        stamp = max(self._last_timestamp + 1, int(timestamp_ms - self._origin_ms))
        self._last_timestamp = stamp
        try:
            h, w = bgr.shape[:2]
            image = bgr
            if w > self.processing_width:
                image = cv2.resize(bgr, (self.processing_width, max(1, round(h * self.processing_width / w))))
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            result = self._landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), stamp)
            self.last_error = None
            self._last_reported_error = None
            if not result.pose_landmarks:
                return None
            if self.export_world and result.pose_world_landmarks:
                self.last_world_landmarks = [Landmark(p.x, p.y, p.z, p.visibility, p.presence)
                                             for p in result.pose_world_landmarks[0]]
            return [Landmark(p.x, p.y, p.z, p.visibility, p.presence) for p in result.pose_landmarks[0]]
        except Exception as exc:
            # A bad inference frame must not terminate an ongoing measurement.
            self.last_error = str(exc)
            if self.last_error != self._last_reported_error:
                print(f"Pose inference failed (frame marked missing): {exc}")
                self._last_reported_error = self.last_error
            return None

    def close(self):
        self._landmarker.close()
