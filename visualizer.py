"""Single OpenCV window: letterboxed video, measurement panel and bounded live plot."""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from pelvis_analyzer import landmark_valid

# Official Pose 33-landmark topology (Tasks API, independent of mp.solutions).
CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28),
    (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32),
)
TEXT = (220, 226, 233)
MUTED = (150, 160, 175)
CYAN = (230, 210, 70)
YELLOW = (30, 225, 255)


def text(image, value, xy, scale=.55, color=TEXT, thickness=1):
    cv2.putText(image, value, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def degrees(value):
    return "N/A" if value is None else f"{value:.2f} deg"


class Visualizer:
    title = "Running Pose Analysis - Pelvic Obliquity (2D)"

    def __init__(self, confidence=.5):
        self.confidence = confidence
        self.history = deque(maxlen=900)
        self.width = 1320
        self.height = 720

    def reset(self):
        self.history.clear()

    def add(self, timestamp_ms, measurement):
        self.history.append((timestamp_ms / 1000, measurement.raw_deg, measurement.smoothed_deg))

    def _skeleton(self, frame, landmarks, measurement, mirror):
        view = frame.copy()
        h, w = view.shape[:2]
        if landmarks:
            points = {i: (round(p.x * (w-1)), round(p.y * (h-1)))
                      for i, p in enumerate(landmarks) if landmark_valid(p, self.confidence)}
            for a, b in CONNECTIONS:
                if a in points and b in points and (a, b) != (23, 24):
                    cv2.line(view, points[a], points[b], CYAN, 2, cv2.LINE_AA)
            for i, pos in points.items():
                cv2.circle(view, pos, 5 if i in (23, 24) else 3, YELLOW if i in (23, 24) else (100, 240, 140), -1, cv2.LINE_AA)
            if measurement.valid and 23 in points and 24 in points:
                left, right = points[23], points[24]
                center = ((left[0] + right[0]) // 2, (left[1] + right[1]) // 2)
                half = max(40, abs(left[0]-right[0]))
                cv2.line(view, (max(0, center[0]-half), center[1]), (min(w-1, center[0]+half), center[1]), (200, 200, 200), 1, cv2.LINE_AA)
                cv2.line(view, left, right, YELLOW, 4, cv2.LINE_AA)
        return cv2.flip(view, 1) if mirror else view

    def render(self, frame, landmarks, measurement, logger, capture_fps=0, processing_fps=0,
               paused=False, mirror=False, pose_error=False, waiting=False, source_label="camera", status=""):
        canvas = np.full((self.height, self.width, 3), (23, 26, 32), np.uint8)
        view = self._skeleton(frame, landmarks, measurement, mirror)
        h, w = view.shape[:2]
        scale = min(900 / w, 610 / h)
        resized = cv2.resize(view, (max(1, round(w*scale)), max(1, round(h*scale))))
        rh, rw = resized.shape[:2]
        x, y = (900-rw)//2, 52+(610-rh)//2
        canvas[y:y+rh, x:x+rw] = resized
        state = "PAUSED" if paused else ("RECORDING" if logger.active else "PREVIEW / STOPPED")
        if paused and logger.active:
            state += " (recording armed)"
        text(canvas, state, (20, 30), .7, (60, 100, 255) if logger.active else CYAN, 2)
        text(canvas, f"{source_label} | Mirror: {'ON' if mirror else 'OFF'}", (430, 30), .5)
        detection = "WAITING FOR FRAME" if waiting else ("INFERENCE ERROR" if pose_error else ("POSE OK / HIPS VALID" if measurement.valid else "HIPS N/A / LOW CONFIDENCE"))
        text(canvas, detection, (20, 680), .55, CYAN if measurement.valid and not waiting else YELLOW)
        label = "Video FPS (metadata)" if source_label == "video" else "Capture FPS"
        text(canvas, f"{label}: {capture_fps:.1f} | Processing FPS: {processing_fps:.1f}", (20, 704), .5)
        cv2.rectangle(canvas, (900, 0), (1319, 719), (32, 36, 44), -1)
        x = 922
        text(canvas, "Pelvic Obliquity (2D)", (x, 38), .72, TEXT, 2)
        text(canvas, "Current / raw", (x, 77), .5, MUTED)
        text(canvas, degrees(measurement.raw_deg), (x, 133), 1.4, YELLOW, 2)
        text(canvas, f"Median: {degrees(measurement.smoothed_deg)}", (x, 174), .73, CYAN, 2)
        text(canvas, f"Session max (raw): {degrees(logger.maximum)}", (x, 215), .52)
        text(canvas, f"Session mean (raw): {degrees(logger.mean)}", (x, 245), .52)
        text(canvas, f"Elapsed: {logger.elapsed_s:.2f} s", (x, 275), .58)
        text(canvas, f"Rows: {logger.rows} | Valid: {logger.valid_count}", (x, 304), .5, MUTED)
        self._graph(canvas)
        text(canvas, "Image-plane hip-line angle only.", (x, 575), .48, MUTED)
        text(canvas, "NOT anatomical anterior tilt or 3D.", (x, 598), .46, MUTED)
        text(canvas, "S: Start/Stop   R: Save + Reset", (x, 638), .48)
        text(canvas, "P: Pause   F: Mirror   Q: Quit", (x, 663), .48)
        text(canvas, status[:47], (x, 698), .43, YELLOW)
        return canvas

    def _graph(self, canvas):
        x0, y0, width, height = 947, 357, 345, 162
        text(canvas, "Live: raw / median (last 20 s)", (922, 337), .48, MUTED)
        cv2.rectangle(canvas, (x0, y0), (x0+width, y0+height), (23, 26, 32), -1)
        end = self.history[-1][0] if self.history else 0
        values = [value for sample in self.history if sample[0] >= end-20 for value in sample[1:] if value is not None]
        upper = min(90, max(15, np.ceil(max(values, default=0)*1.2/15)*15))
        for angle in np.linspace(0, upper, 4):
            y = y0+height-round(angle/upper*height)
            cv2.line(canvas, (x0, y), (x0+width, y), (56, 60, 68), 1)
            text(canvas, f"{angle:g}", (914, y+4), .35, MUTED)
        if not self.history:
            return
        end = self.history[-1][0]
        start = end-20
        for index, color in ((1, YELLOW), (2, CYAN)):
            previous = None
            for sample in self.history:
                t, value = sample[0], sample[index]
                if t < start or value is None:
                    previous = None
                    continue
                pos = (x0+round((t-start)/20*width), y0+height-round(value/upper*height))
                if previous is not None and t-previous[0] <= .5:
                    cv2.line(canvas, previous[1], pos, color, 1, cv2.LINE_AA)
                else:
                    cv2.circle(canvas, pos, 1, color, -1)
                previous = (t, pos)
        text(canvas, "-20 s", (x0, 541), .38, MUTED)
        text(canvas, "now", (x0+width-28, 541), .38, MUTED)
