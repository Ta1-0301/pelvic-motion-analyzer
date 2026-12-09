"""OpenCV sources. Cameras use a latest-frame worker to avoid inference backlog."""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import os
from pathlib import Path
import threading
import time

import cv2
import numpy as np


class CaptureError(RuntimeError):
    pass


@dataclass(frozen=True)
class Frame:
    image: np.ndarray
    timestamp_ms: float  # monotonic host acquisition time OR video presentation time
    camera_fps: float   # delivered capture FPS, not the requested device FPS
    sequence: int


def backend_choices(name: str) -> list[tuple[str, int]]:
    choices = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "any": cv2.CAP_ANY}
    if name == "auto":
        return [(n, choices[n]) for n in (("dshow", "msmf") if os.name == "nt" else ("any",))]
    return [(name, choices[name])]


def open_camera(index: int, backend: str, width: int, height: int):
    failures = []
    for label, api in backend_choices(backend):
        cap = cv2.VideoCapture(index, api)
        success = False
        try:
            if not cap.isOpened():
                failures.append(f"{label}: cannot open")
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # best effort; not supported by all drivers
            ok, image = cap.read()
            stamp = time.perf_counter_ns() / 1_000_000
            if ok and image is not None and image.size:
                success = True
                return cap, image, stamp, label
            failures.append(f"{label}: opened, but no frames")
        except cv2.error as exc:
            failures.append(f"{label}: {exc}")
        finally:
            if not success:
                cap.release()
    raise CaptureError(
        f"Camera {index} failed ({'; '.join(failures)}).\n"
        "Pixel: unlock phone, select USB > Webcam, use a data-capable USB cable.\n"
        "Windows: enable Settings > Privacy & security > Camera > desktop app access.\n"
        "Close Teams/Zoom/Camera; try --list-cameras or --backend dshow / msmf."
    )


def list_cameras(max_index: int, backend: str) -> None:
    print("Probing camera indices (this can take a while). Names are not exposed by OpenCV.")
    found = False
    for index in range(max_index + 1):
        for label, api in backend_choices(backend):
            cap = cv2.VideoCapture(index, api)
            try:
                if cap.isOpened():
                    ok, image = cap.read()
                    if ok and image is not None:
                        h, w = image.shape[:2]
                        print(f"  index={index} backend={label} {w}x{h}")
                        found = True
            finally:
                cap.release()
    if not found:
        print("No readable camera. Check USB webcam mode, permissions and other camera apps.")


class CameraSource:
    is_video = False

    def __init__(self, index=0, backend="auto", width=1280, height=720):
        self.cap, image, stamp, self.backend = open_camera(index, backend, width, height)
        self.nominal_fps = self.cap.get(cv2.CAP_PROP_FPS)
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._latest = Frame(image, stamp, 0.0, 0)
        self._delivered = -1
        self._error = None
        self._thread = threading.Thread(target=self._capture, daemon=True, name="camera-reader")
        self._thread.start()

    def _capture(self):
        stamps = deque([self._latest.timestamp_ms], maxlen=60)
        failures = 0
        try:
            while not self._stop.is_set():
                ok, image = self.cap.read()
                stamp = time.perf_counter_ns() / 1_000_000
                if not ok or image is None or not image.size:
                    failures += 1
                    if failures >= 20:
                        raise CaptureError("Camera disconnected or 20 consecutive reads failed. Check USB connection.")
                    self._stop.wait(0.05)
                    continue
                failures = 0
                stamps.append(stamp)
                fps = (len(stamps) - 1) * 1000 / (stamps[-1] - stamps[0]) if stamps[-1] > stamps[0] else 0.0
                with self._condition:
                    self._latest = Frame(image, stamp, fps, self._latest.sequence + 1)
                    self._condition.notify_all()
        except Exception as exc:
            with self._condition:
                self._error = CaptureError(str(exc))
                self._condition.notify_all()
        finally:
            self.cap.release()

    def read(self, timeout=0.1) -> Frame | None:
        with self._condition:
            self._condition.wait_for(
                lambda: self._error is not None or self._latest.sequence != self._delivered,
                timeout=timeout,
            )
            if self._error:
                raise self._error
            if self._latest.sequence == self._delivered:
                return None
            self._delivered = self._latest.sequence
            return self._latest

    def close(self):
        self._stop.set()
        self._thread.join(timeout=3)
        if self._thread.is_alive():
            print("Warning: camera driver read is blocked; reader will release device when it returns.")


class VideoSource:
    is_video = True
    backend = "file"

    def __init__(self, path: str):
        if not Path(path).is_file():
            raise CaptureError(f"Video file not found: {path}")
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            self.cap.release()
            raise CaptureError(f"Cannot decode video: {path}. Check file/codec; try H.264 MP4.")
        self.nominal_fps = self.cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(self.nominal_fps) or self.nominal_fps <= 0:
            self.cap.release()
            raise CaptureError("Video has no valid FPS metadata; re-encode with a fixed frame rate.")
        self._sequence = 0
        self._previous_ms = -1.0
        self.used_fallback = False
        self._warned = False

    def read(self, timeout=0.1) -> Frame | None:
        ok, image = self.cap.read()
        if not ok or image is None:
            total = self.cap.get(cv2.CAP_PROP_FRAME_COUNT)
            if total > 0 and self._sequence + 1 < total:
                raise CaptureError(f"Video decoding stopped early at frame {self._sequence}/{int(total)}.")
            return None  # EOF (some codecs do not distinguish EOF from decoding errors)
        stamp = self.cap.get(cv2.CAP_PROP_POS_MSEC)
        if not np.isfinite(stamp) or stamp < 0 or stamp <= self._previous_ms:
            stamp = max(self._sequence * 1000 / self.nominal_fps, self._previous_ms + 1000 / self.nominal_fps)
            self.used_fallback = True
            if not self._warned:
                print("Warning: video timestamps unavailable/nonmonotonic; using nominal FPS fallback.")
                self._warned = True
        self._previous_ms = stamp
        frame = Frame(image, stamp, self.nominal_fps, self._sequence)
        self._sequence += 1
        return frame

    def close(self):
        self.cap.release()


def preview():
    parser = argparse.ArgumentParser(description="Phase 1: camera/video preview")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--backend", choices=["auto", "dshow", "msmf", "any"], default="auto")
    parser.add_argument("--video")
    parser.add_argument("--list-cameras", action="store_true")
    parser.add_argument("--max-camera-index", type=int, default=5)
    args = parser.parse_args()
    if args.list_cameras:
        list_cameras(args.max_camera_index, args.backend)
        return
    source = None
    try:
        source = VideoSource(args.video) if args.video else CameraSource(args.camera, args.backend)
        while True:
            frame = source.read()
            if frame is None and source.is_video:
                break
            if frame is not None:
                cv2.imshow("Camera preview - Q to exit", frame.image)
            delay = max(1, round(1000 / source.nominal_fps)) if source.is_video else 1
            if cv2.waitKey(delay) & 0xFF in (ord("q"), ord("Q")):
                break
    finally:
        if source:
            source.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        preview()
    except (CaptureError, cv2.error) as error:
        raise SystemExit(str(error))
