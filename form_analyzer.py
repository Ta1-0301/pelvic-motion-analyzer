"""View-specific image-plane geometry; independent of UI, storage and MediaPipe."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math

import numpy as np

from pelvis_analyzer import landmark_valid

NAN = float('nan')
FRONT_METRICS = (
    'pelvic_obliquity_signed_deg', 'pelvic_obliquity_abs_deg', 'shoulder_tilt_deg',
    'hip_center_x', 'hip_center_lateral_displacement',
    'left_knee_x', 'left_knee_y', 'right_knee_x', 'right_knee_y',
    'left_ankle_x', 'left_ankle_y', 'right_ankle_x', 'right_ankle_y',
    'knee_right_minus_left_x', 'knee_right_minus_left_y',
    'ankle_right_minus_left_x', 'ankle_right_minus_left_y',
)
SIDE_METRICS = (
    'trunk_lean_deg', 'left_hip_angle_deg', 'right_hip_angle_deg',
    'left_knee_angle_deg', 'right_knee_angle_deg', 'hip_center_y',
    'vertical_excursion_normalized', 'left_leg_swing_deg', 'right_leg_swing_deg',
)


def joint_angle(a, vertex, b):
    """Interior angle [0,180], degeneracy/missing -> NaN. Coordinates are pixels."""
    if a is None or vertex is None or b is None:
        return NAN
    u, v = np.asarray(a)-vertex, np.asarray(b)-vertex
    denominator = np.linalg.norm(u)*np.linalg.norm(v)
    if not np.isfinite(denominator) or denominator < 1e-8:
        return NAN
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v)/denominator, -1, 1))))


@dataclass
class FormMeasurement:
    mode: str = 'front'
    raw: dict = field(default_factory=dict)
    smoothed: dict = field(default_factory=dict)
    landmarks: list = field(default_factory=list)  # original, never mirrored; rejected points None
    original_landmarks: list = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def primary(self):
        return 'pelvic_obliquity_abs_deg' if self.mode == 'front' else 'trunk_lean_deg'

    @property
    def valid(self):
        return math.isfinite(self.raw.get(self.primary, NAN))

    @property
    def raw_deg(self):  # compatibility with original skeleton renderer
        value = self.raw.get(self.primary, NAN)
        return value if math.isfinite(value) else None

    @property
    def smoothed_deg(self):
        value = self.smoothed.get(self.primary, NAN)
        return value if math.isfinite(value) else None


class FormAnalyzer:
    def __init__(self, mode='front', window=5, confidence=.5, min_hip_distance_px=10,
                 min_hip_distance_ratio=.015, facing='right', excursion_window_s=2,
                 jump_speed=4, camera_roll_deg=None):
        if mode not in ('front', 'side') or facing not in ('left', 'right'):
            raise ValueError('Invalid mode or facing')
        if window < 1 or not math.isfinite(excursion_window_s) or excursion_window_s <= 0 or not math.isfinite(jump_speed) or jump_speed <= 0:
            raise ValueError('Invalid filter/window/jump setting')
        self.mode, self.facing = mode, facing
        self.window = window
        self.confidence = confidence
        self.min_px, self.min_ratio = min_hip_distance_px, min_hip_distance_ratio
        self.excursion_window_s = excursion_window_s
        self.jump_speed = jump_speed
        self.camera_roll_deg = camera_roll_deg
        self.reset()

    def reset(self):
        self.filters = {}
        self.previous = {}
        self.last_ms = None
        self.vertical = deque()
        self.origin_x = None

    def reset_temporal(self):
        origin = self.origin_x
        self.reset()
        self.origin_x = origin

    def set_mode(self, mode):
        if mode not in ('front', 'side'):
            raise ValueError('Unknown view mode')
        self.mode = mode
        self.reset()

    def analyze(self, landmarks, width, height, timestamp_ms):
        if width <= 0 or height <= 0 or not math.isfinite(timestamp_ms):
            raise ValueError('Positive image dimensions and finite timestamps required')
        if self.last_ms is not None and not 0 < timestamp_ms-self.last_ms <= 500:
            self.filters.clear()
            self.previous.clear()
            self.vertical.clear()
        self.last_ms = timestamp_ms
        originals = list(landmarks or [])
        accepted, pixels, warnings = [None]*33, {}, []
        if self.camera_roll_deg is None:
            warnings.append('LEVEL NOT CALIBRATED: check camera with a spirit level')
        roll = math.radians(-(self.camera_roll_deg or 0))
        rotation = np.array([[math.cos(roll), -math.sin(roll)], [math.sin(roll), math.cos(roll)]])
        for i, point in enumerate(originals[:33]):
            if not landmark_valid(point, self.confidence):
                self.previous.pop(i, None)
                continue
            previous = self.previous.get(i)
            self.previous[i] = (point.x, point.y, timestamp_ms)
            if previous:
                dt = (timestamp_ms-previous[2])/1000
                distance = math.hypot(point.x-previous[0], point.y-previous[1])
                if 0 < dt <= .5 and distance > max(.15, self.jump_speed*dt):
                    warnings.append(f'COORDINATE JUMP: landmark {i}')
                    continue
            accepted[i] = point
            pixels[i] = rotation @ (np.array([point.x*width, point.y*height]) - [width/2, height/2]) + [width/2, height/2]
        if not originals or any(i < len(originals) and originals[i] is not None and
                                (originals[i].x is None or originals[i].y is None or
                                 not 0 <= originals[i].x <= 1 or not 0 <= originals[i].y <= 1)
                                for i in (11, 12, 23, 24, 27, 28)):
            warnings.append('SUBJECT MISSING / OUT OF FRAME')
        if any(accepted[i] is None for i in (11, 12, 23, 24, 27, 28)):
            warnings.append('BODY INCOMPLETE / LOW CONFIDENCE')
        raw = dict.fromkeys(FRONT_METRICS if self.mode == 'front' else SIDE_METRICS, NAN)

        def center(a, b):
            return (pixels[a]+pixels[b])/2 if a in pixels and b in pixels else None

        hips, shoulders = center(23, 24), center(11, 12)
        if self.mode == 'front':
            # Original pixel geometry and width gate, additionally allowing roll correction.
            if 23 in pixels and 24 in pixels:
                dx, dy = pixels[24]-pixels[23]
                if abs(dx) >= max(self.min_px, width*self.min_ratio) and dx != 0:
                    raw['pelvic_obliquity_signed_deg'] = float(np.degrees(np.arctan2(dy, abs(dx))))
                    raw['pelvic_obliquity_abs_deg'] = abs(raw['pelvic_obliquity_signed_deg'])
            if 11 in pixels and 12 in pixels:
                dx, dy = pixels[12]-pixels[11]
                if abs(dx) >= max(self.min_px, width*self.min_ratio):
                    raw['shoulder_tilt_deg'] = float(np.degrees(np.arctan2(abs(dy), abs(dx))))
            if hips is not None:
                x = float(hips[0]/width)
                if self.origin_x is None:
                    self.origin_x = x
                raw['hip_center_x'] = x
                raw['hip_center_lateral_displacement'] = x-self.origin_x
            for name, left, right in (('knee', 25, 26), ('ankle', 27, 28)):
                for side, index in (('left', left), ('right', right)):
                    if index in pixels:
                        raw[f'{side}_{name}_x'], raw[f'{side}_{name}_y'] = (pixels[index]/[width, height]).tolist()
                if left in pixels and right in pixels:
                    dx, dy = (pixels[right]-pixels[left])/[width, height]
                    raw[f'{name}_right_minus_left_x'], raw[f'{name}_right_minus_left_y'] = float(dx), float(dy)
        else:
            direction = 1 if self.facing == 'right' else -1
            if hips is not None and shoulders is not None:
                dx, dy = shoulders-hips
                if np.linalg.norm(shoulders-hips) > 1e-8:
                    raw['trunk_lean_deg'] = float(np.degrees(np.arctan2(direction*dx, -dy)))
            for side, shoulder, hip, knee, ankle in (('left', 11, 23, 25, 27), ('right', 12, 24, 26, 28)):
                raw[f'{side}_hip_angle_deg'] = joint_angle(pixels.get(shoulder), pixels.get(hip), pixels.get(knee))
                raw[f'{side}_knee_angle_deg'] = joint_angle(pixels.get(hip), pixels.get(knee), pixels.get(ankle))
                if hip in pixels and knee in pixels:
                    dx, dy = pixels[knee]-pixels[hip]
                    if math.hypot(dx, dy) > 1e-8:
                        raw[f'{side}_leg_swing_deg'] = float(np.degrees(np.arctan2(direction*dx, dy)))
            if hips is not None:
                y = float(hips[1]/height)
                raw['hip_center_y'] = y
                self.vertical.append((timestamp_ms, y))
                while self.vertical and self.vertical[0][0] < timestamp_ms-self.excursion_window_s*1000:
                    self.vertical.popleft()
                # Need two observations, not a misleading initial zero excursion.
                if len(self.vertical) >= 2:
                    ys = [item[1] for item in self.vertical]
                    raw['vertical_excursion_normalized'] = max(ys)-min(ys)
            else:
                self.vertical.clear()
        smoothed = {}
        for key, value in raw.items():
            history = self.filters.setdefault(key, deque(maxlen=self.window))
            if not math.isfinite(value):
                history.clear()
                smoothed[key] = NAN
            else:
                history.append(value)
                smoothed[key] = float(np.median(history))
        return FormMeasurement(self.mode, raw, smoothed, accepted, originals, warnings)
