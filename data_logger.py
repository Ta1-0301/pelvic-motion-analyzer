"""Streaming, exclusive-create CSV sessions plus clock/configuration sidecar JSON."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
import uuid

from pelvis_analyzer import PelvisMeasurement, landmark_valid

ROOT = Path(__file__).resolve().parent
COLUMNS = (
    "timestamp_ms", "elapsed_time_s", "left_hip_x", "left_hip_y", "right_hip_x", "right_hip_y",
    "pelvic_angle_raw_deg", "pelvic_angle_smoothed_deg", "left_hip_visibility",
    "right_hip_visibility", "detection_valid", "camera_fps",
)


class DataLogger:
    def __init__(self, output_dir=ROOT / "output" / "data", confidence=.5):
        self.output_dir = Path(output_dir)
        self.confidence = confidence
        self._file = None
        self.path = None
        self.reset()

    @property
    def active(self):
        return self._file is not None

    @property
    def mean(self):
        return self.total / self.valid_count if self.valid_count else None

    def reset(self):
        if self.active:
            raise RuntimeError("Stop/save the current session before reset")
        self.rows = self.valid_count = 0
        self.total = 0.0
        self.maximum = None
        self.elapsed_s = 0.0
        self.origin_ms = None
        self.metadata = {}

    def start(self, configuration: dict):
        if self.active:
            raise RuntimeError("Session already active")
        self.reset()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        name = f"pelvis_{datetime.now():%Y%m%d_%H%M%S_%f}_{uuid.uuid4().hex[:8]}.csv"
        self.path = self.output_dir / name
        self._file = self.path.open("x", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=COLUMNS)
        self.metadata = {
            "schema_version": 1,
            "session_started_utc": datetime.now(timezone.utc).isoformat(),
            "clock_anchor": {"unix_time_ns": time.time_ns(), "host_monotonic_ms": time.perf_counter_ns()/1_000_000},
            "configuration": configuration,
            "coordinates": "unmirrored source pixels (normalized x * width, y * height); low-confidence points blank",
            "angle": "absolute image-plane hip-line angle; not anatomical anterior tilt or 3D",
            "timestamp_ms": "relative to first acquired frame logged after S; video uses presentation time",
            "events": [],
        }
        self._writer.writeheader()
        self._file.flush()
        self._write_metadata()
        print(f"Recording: {self.path}")

    def _write_metadata(self):
        if self.path:
            with self.path.with_suffix(".json").open("w", encoding="utf-8") as out:
                json.dump(self.metadata, out, ensure_ascii=False, indent=2)

    def event(self, name, value=None):
        if self.active:
            self.metadata["events"].append({
                "event": name, "value": value,
                "host_monotonic_ms": time.perf_counter_ns()/1_000_000,
                "last_frame_elapsed_s": self.elapsed_s,
            })

    def log(self, timestamp_ms: float, measurement: PelvisMeasurement, width: int, height: int, camera_fps: float):
        if not self.active:
            return
        if self.origin_ms is None:
            self.origin_ms = timestamp_ms
            self.metadata["first_frame_source_timestamp_ms"] = timestamp_ms
            self.metadata["source_image_width"] = width
            self.metadata["source_image_height"] = height
            self._write_metadata()
        elapsed_ms = timestamp_ms - self.origin_ms
        if elapsed_ms < self.elapsed_s*1000 - 1e-6:
            raise ValueError("Frame timestamps moved backwards")
        self.elapsed_s = elapsed_ms / 1000
        left, right = measurement.left, measurement.right

        def coords(point):
            return (point.x * width, point.y * height) if landmark_valid(point, self.confidence) else (None, None)

        def visibility(point):
            if point is None or point.visibility is None:
                return None
            return point.visibility if math.isfinite(point.visibility) else None

        lx, ly = coords(left)
        rx, ry = coords(right)
        self._writer.writerow(dict(zip(COLUMNS, (
            round(elapsed_ms, 3), round(self.elapsed_s, 6), lx, ly, rx, ry,
            measurement.raw_deg, measurement.smoothed_deg, visibility(left), visibility(right),
            int(measurement.valid), round(camera_fps, 3),
        ))))
        self.rows += 1
        if measurement.valid:
            self.valid_count += 1
            self.total += measurement.raw_deg
            self.maximum = measurement.raw_deg if self.maximum is None else max(self.maximum, measurement.raw_deg)
        if self.rows % 30 == 0:
            self._file.flush()

    def stop(self):
        if not self.active:
            return None
        try:
            self._file.flush()
        finally:
            self._file.close()
            self._file = None
        self.metadata.update({
            "session_ended_utc": datetime.now(timezone.utc).isoformat(),
            "rows": self.rows, "valid_rows": self.valid_count,
            "elapsed_time_s": self.elapsed_s, "mean_raw_deg": self.mean, "maximum_raw_deg": self.maximum,
        })
        self._write_metadata()
        print(f"Saved: {self.path} ({self.rows} rows, {self.valid_count} valid)")
        return self.path
