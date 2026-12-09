"""Phase 1 side-view geometry and quality checks, independent of UI and inference.

Geometry uses (x, y * height / width) for normalized landmarks (x, y),
so both axes are in image-width units, with y increasing downwards.
Different resolutions are comparable if they show the same framing; this
normalization cannot correct camera movement, cropping, or zoom.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import math
from statistics import fmean, median, pstdev

import numpy as np


@dataclass
class FramePose:
    frame_id: int
    timestamp_s: float
    width: int
    height: int
    landmarks: list | None
    image: np.ndarray | None = None
    error: str | None = None
    world_landmarks: list | None = None


@dataclass
class AnalysisResult:
    summary: list[dict]
    frames: list[dict]
    landmarks: list[dict]
    reference_leg_length_px: float | None
    warnings: list[str]


# MediaPipe IDs: shoulder, hip, knee, ankle, heel, foot index (toe).
_SIDE_IDS = {'left': (11, 23, 25, 27, 29, 31), 'right': (12, 24, 26, 28, 30, 32)}
_HIP, _DISPLACEMENT = 'hip_relative_position', 'hip_displacement_percent'
_TRUNK, _DELTA = 'trunk_angle_deg', 'trunk_delta_deg'
_PELVIS = 'pelvic_angle_deg'
_METRICS = (_HIP, _DISPLACEMENT, _TRUNK, _DELTA, _PELVIS)
_MIN_LENGTH = 0.001  # 0.1% of image width; reject collapsed segments.
_FOOT_MOVEMENT = 0.02  # 2% of image width from the first usable foot.
_MAX_GAP_S = 0.5


def _number(value):
    return float(value) if value is not None and math.isfinite(value) else None


def _landmark(point, width, height, threshold):
    values = {key: _number(getattr(point, key, None))
              for key in ('x', 'y', 'z', 'visibility', 'presence')}
    x, y = values['x'], values['y']
    score = values['visibility']
    if score is not None and not 0 <= score <= 1:
        score = None
    presence = values['presence']
    if presence is not None and not 0 <= presence <= 1:
        presence = None
    out_of_frame = any(v is not None and not 0 <= v <= 1 for v in (x, y))
    if getattr(point, 'presence', None) is not None:
        score = min(score, presence) if score is not None and presence is not None else None
    if out_of_frame:
        issue = 'out_of_frame'
    elif x is None or y is None:
        issue = 'missing'
    elif score is None or score < threshold:
        issue = 'low_confidence'
    elif width <= 0 or height <= 0:
        issue = 'invalid_dimensions'
    else:
        issue = None
    values.update(x_px=x * width if x is not None and width > 0 else None,
                  y_px=y * height if y is not None and height > 0 else None)
    return values, score, issue


def _scan_segment(posture, poses, ids, direction, confidence, jump_speed, landmarks):
    rows, legs = [], []
    previous = {}
    last_time = None
    foot_origin = None
    shoulder, hip, knee, ankle, heel, toe = ids
    for pose in poses:
        timestamp = _number(pose.timestamp_s)
        gap = last_time is not None and timestamp is not None and not 0 < timestamp - last_time <= _MAX_GAP_S
        flags = {'gap'} if gap else set()
        if timestamp is None:
            flags.add('invalid_timestamp')
        if gap or timestamp is None:
            previous.clear()
        last_time = timestamp
        if pose.error is not None:
            flags.add('inference_error')
        if pose.width <= 0 or pose.height <= 0:
            flags.add('invalid_dimensions')
        identity = dict(posture=posture, frame_id=pose.frame_id, timestamp=timestamp)
        points, scores = {}, {}
        supplied = pose.landmarks or []
        world = pose.world_landmarks or []
        for index in range(33):
            point = supplied[index] if index < len(supplied) else None
            values, score, issue = _landmark(point, pose.width, pose.height, confidence)
            if pose.error is not None and issue is None:
                issue = 'inference_error'
            if index in ids:
                if issue is None:
                    xy = (values['x'], values['y_px'] / pose.width)
                    if index in previous and timestamp is not None:
                        old_xy, old_time = previous[index]
                        dt = timestamp - old_time
                        if 0 < dt <= _MAX_GAP_S and math.dist(xy, old_xy) > jump_speed * dt:
                            issue = 'jump'
                    if issue is None:
                        points[index], scores[index] = xy, score
                        if timestamp is not None:
                            previous[index] = (xy, timestamp)
                else:
                    previous.pop(index, None)
                if issue is not None:
                    flags.add(issue)
            world_point = world[index] if index < len(world) else None
            values.update({f'world_{axis}': _number(getattr(world_point, axis, None)) for axis in ('x', 'y', 'z')})
            landmarks.append(dict(identity, landmark_id=index, valid=issue is None, quality_flag=issue, **values))
        row = dict(identity, width=pose.width, height=pose.height, error=pose.error,
                   foot_x_width_units=None, foot_y_width_units=None)
        row.update(dict.fromkeys(_METRICS))
        row.update({f'{metric}_detection_confidence': None for metric in _METRICS})
        if heel in points and toe in points:
            foot = tuple((a + b) / 2 for a, b in zip(points[heel], points[toe]))
            row['foot_x_width_units'], row['foot_y_width_units'] = foot
            if foot_origin is None:
                foot_origin = foot
            elif math.dist(foot_origin, foot) > _FOOT_MOVEMENT:
                flags.add('foot_movement')
            if hip in points:
                # Keep width units until the shared reference is known.
                row[_HIP] = direction * (points[hip][0] - foot[0])
                row[f'{_HIP}_detection_confidence'] = min(scores[i] for i in (hip, heel, toe))
        if hip in points and shoulder in points:
            dx = points[shoulder][0] - points[hip][0]
            dy = points[hip][1] - points[shoulder][1]
            if math.hypot(dx, dy) < _MIN_LENGTH:
                flags.add('degenerate_trunk')
            else:
                row[_TRUNK] = math.degrees(math.atan2(direction * dx, dy))
                row[f'{_TRUNK}_detection_confidence'] = min(scores[hip], scores[shoulder])
        if all(i in points for i in (hip, knee, ankle)):
            upper = math.dist(points[hip], points[knee])
            lower = math.dist(points[knee], points[ankle])
            if min(upper, lower) < _MIN_LENGTH:
                flags.add('degenerate_leg')
            else:
                legs.append((upper + lower, pose.width))
        row['quality_flags'] = sorted(flags)
        rows.append(row)
    return rows, legs


def _mean(values):
    values = [value for value in values if value is not None]
    return fmean(values) if values else None


def _median(values):
    values = [value for value in values if value is not None]
    return median(values) if values else None


def _summarize(posture, rows):
    result = dict(posture=posture, total_frame_count=len(rows))
    for metric in _METRICS:
        valid = [row for row in rows if row[metric] is not None]
        values = [row[metric] for row in valid]
        confidence_key = f'{metric}_detection_confidence'
        result[metric] = _median(values)
        result[f'{metric}_valid_count'] = len(valid)
        result[f'{metric}_valid_fraction'] = len(valid) / len(rows) if rows else None
        result[f'{metric}_stddev'] = pstdev(values) if values else None
        result[confidence_key] = _mean(row[confidence_key] for row in valid)
    count = result[f'{_HIP}_valid_count']
    result.update(valid_frame_count=count, valid_frame_fraction=count / len(rows) if rows else None)
    return result


def analyze_postures(
    segments: dict[str, list[FramePose]], *, facing: str, visible_side: str,
    confidence: float = .5, smoothing_window: int = 5, jump_speed: float = 4.,
) -> AnalysisResult:
    """Analyze frames in supplied order, using only the selected anatomical side.

    'N' and 'Neutral' (case-insensitive) identify the baseline. The reference
    is the median usable Neutral hip–knee plus knee–ankle length in width units.
    It is reported in equivalent pixels at the first usable Neutral leg's width.
    Positive values point forward. Hip position is a fraction of the reference
    length, and displacement is its change from the Neutral median, times 100.
    Trunk delta is the change in degrees from the Neutral median trunk angle.

    Summaries use medians of raw valid frames and population standard deviations. Detection
    confidence is the mean of the per-frame minimum visibility/presence of the
    points used for the metric (missing presence does not penalize visibility).
    Selected-side jumps (widths/second) invalidate the affected points. Foot
    drift beyond 2% of image width from the segment's first usable midpoint is
    advisory. Trailing means reset per metric on an invalid sample or a time gap
    (non-increasing or more than 0.5 s). A window of 1 returns the raw values.
    Pelvic angle is not measured in Phase 1. Unavailable values are None.
    """
    if facing not in _SIDE_IDS or visible_side not in _SIDE_IDS:
        raise ValueError('facing and visible_side must be left or right')
    if not 0 <= confidence <= 1:
        raise ValueError('confidence must be between 0 and 1')
    if not isinstance(smoothing_window, int) or smoothing_window < 1:
        raise ValueError('smoothing_window must be a positive integer')
    if not math.isfinite(jump_speed) or jump_speed <= 0:
        raise ValueError('jump_speed must be positive and finite')

    ids = _SIDE_IDS[visible_side]
    direction = 1 if facing == 'right' else -1
    by_posture, landmarks, neutral_rows, neutral_legs = {}, [], [], []
    for posture, poses in segments.items():
        rows, legs = _scan_segment(posture, poses, ids, direction, confidence, jump_speed, landmarks)
        by_posture[posture] = rows
        if posture.strip().casefold() in ('n', 'neutral'):
            neutral_rows.extend(rows)
            neutral_legs.extend(legs)

    frames = [row for rows in by_posture.values() for row in rows]
    warnings = []
    reference_px = None
    if neutral_legs:
        reference = median(length for length, _ in neutral_legs)
        reference_px = reference * neutral_legs[0][1]
        for row in frames:
            if row[_HIP] is not None:
                row[_HIP] /= reference
    else:
        warnings.append('No usable Neutral leg length; hip metrics unavailable.')
        for row in frames:
            row[_HIP] = row[f'{_HIP}_detection_confidence'] = None
    hip_baseline = _median(row[_HIP] for row in neutral_rows)
    trunk_baseline = _median(row[_TRUNK] for row in neutral_rows)
    if neutral_legs and hip_baseline is None:
        warnings.append('No usable Neutral hip position; hip displacement unavailable.')
    if trunk_baseline is None:
        warnings.append('No usable Neutral trunk angle; trunk delta unavailable.')

    def foot_median(rows):
        return tuple(_median(row[key] for row in rows) for key in ('foot_x_width_units', 'foot_y_width_units'))

    neutral_foot = foot_median(neutral_rows)
    summary = []
    for posture, rows in by_posture.items():
        foot = foot_median(rows)
        if None not in (*neutral_foot, *foot) and math.dist(neutral_foot, foot) > _FOOT_MOVEMENT:
            warnings.append(f'{posture}: median foot position differs from Neutral by more than 2% of image width.')
        histories = {metric: deque(maxlen=smoothing_window) for metric in (_HIP, _TRUNK)}
        counts = Counter()
        for row in rows:
            flags = row['quality_flags']
            counts.update(flags)
            for metric, delta, baseline, scale in ((_HIP, _DISPLACEMENT, hip_baseline, 100),
                                                  (_TRUNK, _DELTA, trunk_baseline, 1)):
                value = row[metric]
                if value is not None and baseline is not None:
                    row[delta] = (value - baseline) * scale
                    row[f'{delta}_detection_confidence'] = row[f'{metric}_detection_confidence']
                history = histories[metric]
                if 'gap' in flags or 'invalid_timestamp' in flags or value is None:
                    history.clear()
                if value is not None and 'invalid_timestamp' not in flags:
                    history.append(value)
                row[f'{metric}_smoothed'] = fmean(history) if history else None
        for flag, count in sorted(counts.items()):
            warnings.append(f'{posture}: {flag} in {count}/{len(rows)} frames.')
        summary.append(_summarize(posture, rows))
    return AnalysisResult(summary, frames, landmarks, reference_px, warnings)
