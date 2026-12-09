"""Pure 2D geometry and temporal filtering; no camera or MediaPipe dependency."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Protocol, Sequence

import numpy as np


class LandmarkLike(Protocol):
    x: float
    y: float
    visibility: float
    presence: float


def landmark_valid(point: LandmarkLike | None, threshold: float = 0.5) -> bool:
    if point is None:
        return False
    values = (point.x, point.y, point.visibility, point.presence)
    return (
        all(v is not None and math.isfinite(v) for v in values)
        and 0 <= point.x <= 1 and 0 <= point.y <= 1
        and threshold <= point.visibility <= 1
        and threshold <= point.presence <= 1
    )


def calculate_pelvic_angle(
    left: LandmarkLike | None,
    right: LandmarkLike | None,
    image_width: int,
    image_height: int,
    confidence: float = 0.5,
    min_hip_distance_px: float = 10.0,
    min_hip_distance_ratio: float = 0.015,
) -> float | None:
    """Unsigned image-plane obliquity (0..90 degrees); missing is None, never zero."""
    if image_width <= 0 or image_height <= 0:
        return None
    if not landmark_valid(left, confidence) or not landmark_valid(right, confidence):
        return None
    dx = (right.x - left.x) * image_width
    dy = (right.y - left.y) * image_height
    if abs(dx) < max(min_hip_distance_px, image_width * min_hip_distance_ratio) or dx == 0:
        return None
    return float(np.degrees(np.arctan2(abs(dy), abs(dx))))


@dataclass(frozen=True)
class PelvisMeasurement:
    raw_deg: float | None = None
    smoothed_deg: float | None = None
    left: LandmarkLike | None = None
    right: LandmarkLike | None = None

    @property
    def valid(self) -> bool:
        return self.raw_deg is not None


class PelvisAnalyzer:
    def __init__(self, window=5, confidence=0.5, min_hip_distance_px=10.0, min_hip_distance_ratio=0.015, max_gap_ms=500):
        if window < 1:
            raise ValueError("Smoothing window must be >= 1")
        self.window = deque(maxlen=window)
        self.confidence = confidence
        self.min_px = min_hip_distance_px
        self.min_ratio = min_hip_distance_ratio
        self.max_gap_ms = max_gap_ms
        self._last_ms = None

    def reset(self):
        self.window.clear()
        self._last_ms = None

    def analyze(self, landmarks: Sequence[LandmarkLike] | None, width: int, height: int, timestamp_ms: float) -> PelvisMeasurement:
        if self._last_ms is not None and (timestamp_ms - self._last_ms > self.max_gap_ms or timestamp_ms <= self._last_ms):
            self.window.clear()
        self._last_ms = timestamp_ms
        left = landmarks[23] if landmarks is not None and len(landmarks) > 23 else None
        right = landmarks[24] if landmarks is not None and len(landmarks) > 24 else None
        angle = calculate_pelvic_angle(left, right, width, height, self.confidence, self.min_px, self.min_ratio)
        if angle is None:
            self.window.clear()  # never carry stale valid values across a missing frame
            return PelvisMeasurement(left=left, right=right)
        self.window.append(angle)
        return PelvisMeasurement(angle, float(np.median(self.window)), left, right)
