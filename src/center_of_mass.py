"""2D projected anthropometric COM and independent hip midpoint."""
from dataclasses import dataclass
import math

from .anthropometric_model import Segment
from .posture_analysis import FramePose, _landmark

Point = tuple[float, float]


@dataclass(frozen=True)
class BodyEstimate:
    hip: Point | None
    com: Point | None
    segments: dict[str, Point]
    missing: tuple[str, ...]


def midpoint(points: dict[int, Point], ids: tuple[int, ...]) -> Point | None:
    if not all(i in points for i in ids):
        return None
    return tuple(math.fsum(points[i][axis] for i in ids) / len(ids) for axis in (0, 1))


def weighted_com(positions: dict[str, Point], model: tuple[Segment, ...]) -> Point | None:
    if not model or any(s.name not in positions or not all(map(math.isfinite, positions[s.name])) for s in model):
        return None
    return tuple(math.fsum(s.mass_fraction * positions[s.name][axis] for s in model) for axis in (0, 1))


def estimate_body(points: dict[int, Point], model: tuple[Segment, ...], *, min_length_px: float = 0.) -> BodyEstimate:
    positions = {}
    # Exact, entire chains repeated bilaterally are not independent observations.
    duplicate = set()
    for names, ids in ((('upper_arm', 'forearm', 'hand'), (11, 13, 15, 19)),
                       (('thigh', 'shank', 'foot'), (23, 25, 27, 29, 31))):
        if all(i in points and i + 1 in points and points[i] == points[i + 1] for i in ids):
            duplicate.update(f'{side}_{name}' for side in ('left', 'right') for name in names)
    for segment in model:
        start = midpoint(points, segment.origin_ids)
        end = midpoint(points, segment.distal_ids)
        if segment.name in duplicate or start is None or end is None or math.dist(start, end) < min_length_px:
            continue
        positions[segment.name] = tuple(a + segment.fraction_from_origin * (b - a) for a, b in zip(start, end))
    return BodyEstimate(midpoint(points, (23, 24)), weighted_com(positions, model), positions,
                        tuple(s.name for s in model if s.name not in positions))


def projected_landmarks(pose: FramePose, threshold: float):
    """Preserve normalized raw data; only trusted in-frame image xy become points."""
    points, rows = {}, []
    raw = pose.landmarks or []
    for i in range(33):
        values, _, flag = _landmark(raw[i] if i < len(raw) else None, pose.width, pose.height, threshold)
        flag = 'inference_error' if pose.error else flag
        if not flag:
            points[i] = values['x_px'], values['y_px']
        rows.append(dict(landmark_id=i, validity=not flag, quality_flag=flag, **values))
    return points, rows
