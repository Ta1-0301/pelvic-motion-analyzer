"""Mode-aware OpenCV UI, using the existing topology/rendering helpers."""
from collections import deque
import math

import cv2
import numpy as np

from form_analyzer import FormMeasurement
from pelvis_analyzer import PelvisMeasurement
from visualizer import Visualizer, text, TEXT, MUTED, CYAN, YELLOW

ORANGE = (30, 150, 255)


def display(value, suffix=' deg'):
    precision = 4 if 'norm' in suffix else 2
    return 'N/A' if value is None or not math.isfinite(value) else f'{value:.{precision}f}{suffix}'


class FormVisualizer(Visualizer):
    title = 'Running Form Analyzer'

    def __init__(self, confidence=.5, mode='front', facing='right', camera_roll_deg=None):
        super().__init__(confidence)
        self.mode, self.facing = mode, facing
        self.camera_roll_deg = camera_roll_deg or 0
        self.graph_index = 0
        self.origin_ms = None
        self.history = deque(maxlen=1800)

    @property
    def graph_metric(self):
        choices = ['pelvic_obliquity_signed_deg'] if self.mode == 'front' else [
            'trunk_lean_deg', 'left_knee_angle_deg', 'right_knee_angle_deg', 'hip_center_y']
        return choices[self.graph_index % len(choices)]

    def cycle_graph(self):
        self.graph_index += 1

    def reset(self):
        self.history.clear()
        self.origin_ms = None

    def set_mode(self, mode):
        self.mode = mode
        self.graph_index = 0
        self.reset()

    def add(self, timestamp_ms, measurement):
        if self.origin_ms is None:
            self.origin_ms = timestamp_ms
        self.history.append(((timestamp_ms-self.origin_ms)/1000, measurement.raw.copy(), measurement.smoothed.copy()))

    def _overlay(self, frame, measurement, mirror):
        landmarks = measurement.landmarks
        view = super()._skeleton(frame, landmarks, PelvisMeasurement(), False)
        h, w = frame.shape[:2]
        points = {i: (round(p.x*w), round(p.y*h)) for i, p in enumerate(landmarks) if p is not None}
        labels = []

        def line(a, b, color, thick=3):
            if a in points and b in points:
                cv2.line(view, points[a], points[b], color, thick, cv2.LINE_AA)

        if self.mode == 'front':
            line(11, 12, CYAN)
            if measurement.valid:
                line(23, 24, ORANGE, 4)
                a, b = points[23], points[24]
                center = ((a[0]+b[0])//2, (a[1]+b[1])//2)
                half = max(30, abs(a[0]-b[0]))
                theta = math.radians(self.camera_roll_deg)
                vector = np.array([math.cos(theta), math.sin(theta)])*half
                cv2.line(view, tuple(np.rint(np.array(center)-vector).astype(int)),
                         tuple(np.rint(np.array(center)+vector).astype(int)), TEXT, 1)
                labels.append((center, 'Pelvis '+display(measurement.raw_deg)))
        else:
            if all(i in points for i in (11, 12, 23, 24)):
                shoulders = tuple((np.array(points[11])+points[12])//2)
                hips = tuple((np.array(points[23])+points[24])//2)
                cv2.line(view, shoulders, hips, ORANGE, 4, cv2.LINE_AA)
                theta = math.radians(self.camera_roll_deg)
                vertical = (round(hips[0]+math.sin(theta)*h*.2), round(hips[1]-math.cos(theta)*h*.2))
                cv2.line(view, hips, vertical, MUTED, 1)
                cv2.circle(view, hips, 7, YELLOW, -1)
                labels.append((shoulders, 'Trunk '+display(measurement.raw_deg)))
            for side, hip, knee, ankle, color in [('L', 23, 25, 27, (100, 240, 140)), ('R', 24, 26, 28, (220, 140, 240))]:
                line(hip-12, hip, color)
                line(hip, knee, color)
                line(knee, ankle, color)
                prefix = 'left' if side == 'L' else 'right'
                for index, metric, name in ((hip, 'hip', 'H'), (knee, 'knee', 'K')):
                    value = measurement.raw.get(f'{prefix}_{metric}_angle_deg')
                    if index in points:
                        labels.append((points[index], f'{side} {name}: '+display(value)))
        if mirror:
            view = cv2.flip(view, 1)
        for (x, y), label in labels:
            x = w-1-x if mirror else x
            x = min(max(0, x+8), max(0, w-220))
            text(view, label, (x, max(20, min(h-8, y-10))), .45, YELLOW)
        return view

    def render(self, frame, landmarks, measurement, logger, capture_fps=0, processing_fps=0,
               paused=False, mirror=False, pose_error=False, waiting=False, source_label='camera', status=''):
        canvas = np.full((720, 1320, 3), (23, 26, 32), np.uint8)
        if waiting:
            measurement = FormMeasurement(self.mode)
        view = self._overlay(frame, measurement, mirror)
        h, w = view.shape[:2]
        ratio = min(895/w, 405/h)
        resized = cv2.resize(view, (max(1, round(w*ratio)), max(1, round(h*ratio))))
        rh, rw = resized.shape[:2]
        canvas[86+(405-rh)//2:86+(405-rh)//2+rh, (900-rw)//2:(900-rw)//2+rw] = resized
        state = 'PAUSED' if paused else ('RECORDING' if logger.active else 'PREVIEW / STOPPED')
        text(canvas, f'Running Form Analyzer | {self.mode.upper()} VIEW | {state}', (18, 28), .7, ORANGE, 2)
        connection = 'WAITING' if waiting else 'CONNECTED'
        fps_label = 'Video nominal FPS' if source_label == 'video' else 'Capture FPS'
        text(canvas, f'{source_label}: {connection} | {fps_label}: {capture_fps:.1f} | Processing FPS: {processing_fps:.1f} | Mirror: {mirror}', (18, 56), .48)
        text(canvas, f'Facing (source): {self.facing} | S: Record/Save  R: Reset  P: Pause  F: Mirror  M: Mode (stopped)  G: Graph  T: Step  Q: Quit', (18, 78), .43, MUTED)
        cv2.rectangle(canvas, (905, 86), (1319, 498), (32, 36, 44), -1)
        values = measurement.raw
        x = 923
        if self.mode == 'front':
            text(canvas, 'Pelvic Obliquity (2D)', (x, 116), .65, TEXT, 2)
            text(canvas, display(values.get('pelvic_obliquity_abs_deg')), (x, 163), 1.2, ORANGE, 2)
            lines = [
                'Median: '+display(measurement.smoothed.get('pelvic_obliquity_abs_deg')),
                'Signed (R lower +): '+display(values.get('pelvic_obliquity_signed_deg')),
                'Shoulder Tilt: '+display(values.get('shoulder_tilt_deg')),
                'Session maximum: '+display(logger.maximum), 'Session average: '+display(logger.mean),
                'Tilt ROM: '+display(logger.stats.get('pelvic_obliquity_abs_deg').rom if 'pelvic_obliquity_abs_deg' in logger.stats else None),
                'Signed bias: '+display(logger.stats.get('pelvic_obliquity_signed_deg').mean if 'pelvic_obliquity_signed_deg' in logger.stats else None),
                'Hip lateral: '+display(values.get('hip_center_lateral_displacement'), ' norm'),
                'Knee R-L y: '+display(values.get('knee_right_minus_left_y'), ' norm'),
                'Ankle R-L y: '+display(values.get('ankle_right_minus_left_y'), ' norm'),
                'Drop L/R [deg]: '+display(logger.left_drop.mean, '')+' / '+display(logger.right_drop.mean, ''),
            ]
        else:
            text(canvas, 'Trunk Lean (2D)', (x, 116), .65, TEXT, 2)
            text(canvas, display(values.get('trunk_lean_deg')), (x, 163), 1.2, ORANGE, 2)
            lines = ['Median: '+display(measurement.smoothed.get('trunk_lean_deg')),
                     'Hip L: '+display(values.get('left_hip_angle_deg')),
                     'Hip R: '+display(values.get('right_hip_angle_deg')),
                     'Knee L: '+display(values.get('left_knee_angle_deg')),
                     'Knee R: '+display(values.get('right_knee_angle_deg')),
                     'Hip-center y: '+display(values.get('hip_center_y'), ' norm'),
                     'Vertical ROM: '+display(values.get('vertical_excursion_normalized'), ' norm'),
                     'Swing L: '+display(values.get('left_leg_swing_deg')),
                     'Swing R: '+display(values.get('right_leg_swing_deg')),
                     'Not anatomical pelvic anterior tilt.']
        for index, label in enumerate(lines):
            text(canvas, label, (x, 196+index*25), .48, CYAN if index == 0 else TEXT)
        text(canvas, f'Elapsed: {logger.elapsed_s:.2f} s | Frames: {logger.rows} | Primary valid: {logger.valid_count}', (18, 513), .48)
        self._form_graph(canvas)
        warning = 'WAITING FOR FRAME' if waiting else ('INFERENCE ERROR' if pose_error else '; '.join(measurement.warnings))
        text(canvas, warning[:150] or 'POSE TRACKED (per-metric validity)', (18, 682), .45, YELLOW)
        text(canvas, status[:150]+' | 2D proxies only; views are NOT synchronized.', (18, 707), .43, MUTED)
        return canvas

    def _form_graph(self, canvas):
        metric = self.graph_metric
        unit = 'deg' if metric.endswith('_deg') else 'normalized'
        text(canvas, f'{metric} [{unit}] | raw: orange / median: cyan | X: elapsed time (s), rolling 20s', (18, 538), .45)
        x0, y0, width, height = 70, 550, 1220, 94
        end = self.history[-1][0] if self.history else 0
        start, right = max(0, end-20), max(20, end)
        samples = [sample for sample in self.history if sample[0] >= start]
        values = [sample[i].get(metric, float('nan')) for sample in samples for i in (1, 2)]
        values = [value for value in values if math.isfinite(value)]
        low, high = (min(values), max(values)) if values else (0, 1 if unit == 'normalized' else 15)
        padding = max((high-low)*.1, .01 if unit == 'normalized' else 2)
        low, high = low-padding, high+padding
        for value in np.linspace(low, high, 3):
            y = y0+height-round((value-low)/(high-low)*height)
            cv2.line(canvas, (x0, y), (x0+width, y), (56, 60, 68), 1)
            text(canvas, f'{value:.2f}', (5, y+4), .35, MUTED)
        for i, color in ((1, ORANGE), (2, CYAN)):
            previous = None
            for t, raw, smooth in samples:
                value = (raw if i == 1 else smooth).get(metric, float('nan'))
                if not math.isfinite(value):
                    previous = None
                    continue
                pos = (x0+round((t-start)/(right-start)*width), y0+height-round((value-low)/(high-low)*height))
                if previous and t-previous[0] <= .5:
                    cv2.line(canvas, previous[1], pos, color, 1, cv2.LINE_AA)
                else:
                    cv2.circle(canvas, pos, 1, color, -1)
                previous = (t, pos)
        text(canvas, f'{start:.1f}', (x0, 662), .35, MUTED)
        text(canvas, f'{right:.1f} s', (x0+width-65, 662), .35, MUTED)
