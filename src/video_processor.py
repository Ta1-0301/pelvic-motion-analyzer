"""Bounded, sequential video pose extraction for manually selected time ranges."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
import math
from os import PathLike, fspath
from typing import TYPE_CHECKING

import cv2
from numpy import ndarray

from .posture_analysis import FramePose

if TYPE_CHECKING:
    from pose_estimator import PoseEstimator


MAX_DURATION_S = 300
MAX_DECODED_FRAMES = 18_000
MAX_INFERENCE_FRAMES = 3_600


@dataclass(frozen=True)
class VideoInfo:
    fps: float
    width: int
    height: int
    duration_s: float
    frame_count: int


@dataclass
class VideoResult:
    segments: dict[str, list[FramePose]]
    warnings: list[str]


@contextmanager
def _capture(path: str | PathLike[str]):
    capture = cv2.VideoCapture(fspath(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        yield capture
    finally:
        capture.release()


def _metadata(capture) -> VideoInfo:
    fps = capture.get(cv2.CAP_PROP_FPS)
    width = capture.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
    count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    if not math.isfinite(fps) or fps <= 0 or any(
        not math.isfinite(value) or value < 1 for value in (width, height, count)
    ):
        raise ValueError("Video has invalid FPS, dimensions or frame count metadata.")
    frame_count = int(count)
    return VideoInfo(fps, int(width), int(height), frame_count / fps, frame_count)


def inspect_video(path: str | PathLike[str]) -> VideoInfo:
    """Return nominal metadata for the UI, after checking the video can decode."""
    with _capture(path) as capture:
        info = _metadata(capture)
        ok, image = capture.read()
        if not ok or image is None or not image.size:
            raise ValueError("Video has no decodable frames.")
        return info


def _ordered_intervals(intervals, duration_s):
    if not intervals:
        raise ValueError("Select at least one video interval.")
    ordered = []
    for name, bounds in intervals.items():
        try:
            start, end = bounds
            valid = math.isfinite(start) and math.isfinite(end) and 0 <= start < end <= duration_s
        except (TypeError, ValueError, OverflowError):
            valid = False
        if not valid:
            raise ValueError(f"Invalid interval {name!r}: expected 0 <= start < end <= {duration_s:g}s.")
        ordered.append((start, end, name))
    ordered.sort(key=lambda interval: interval[0])
    if any(left[1] > right[0] for left, right in zip(ordered, ordered[1:])):
        raise ValueError("Video intervals must not overlap.")
    return ordered


def _scan_timestamps(capture, info):
    # Resolve a single time basis before selecting any frames. A bad timestamp
    # cannot prematurely stop decoding or silently change which interval wins.
    stamps = []
    while capture.grab():
        if len(stamps) >= MAX_DECODED_FRAMES:
            raise ValueError(f"Video exceeds the {MAX_DECODED_FRAMES:,}-frame decode limit.")
        stamps.append(capture.get(cv2.CAP_PROP_POS_MSEC))
    if not stamps:
        raise ValueError("Video has no decodable frames.")
    nominal_step = 1000 / info.fps
    if not any(math.isfinite(t) and t > 0 for t in stamps):
        warnings = (["Video timestamps unavailable; nominal FPS was used as a fallback. VFR timing may be inaccurate."]
                    if len(stamps) > 1 or stamps[0] != 0 else [])
        return [i / info.fps for i in range(len(stamps))], warnings
    if not all(math.isfinite(t) and t >= 0 for t in stamps) or any(
        a >= b for a, b in zip(stamps, stamps[1:])
    ):
        raise ValueError("Video timestamps are missing or nonmonotonic. Convert to constant frame rate (CFR) and try again.")
    warnings = []
    if any(abs(b - a - nominal_step) > max(2, nominal_step * 0.05) for a, b in zip(stamps, stamps[1:])):
        warnings.append("Variable frame rate (VFR) detected; interval selection uses decoded timestamps, duration is approximate.")
    return [(t - stamps[0]) / 1000 for t in stamps], warnings


def process_video(
    path: str | PathLike[str],
    intervals: dict[str, tuple[float, float]],
    estimator: PoseEstimator,
    progress: Callable[[float], None] | None = None,
    *, frame_limit: int | None = None, require_constant_rate: bool = False,
) -> VideoResult:
    """Extract poses in [start, end) intervals with a caller-owned VIDEO estimator.

    Pass a fresh PoseEstimator() (default model) for each clip. Capture frames are
    released here; the caller owns the estimator. Limits raise rather than
    returning an incomplete result. Frame IDs are zero-based decode order.
    """
    _, targets, warnings = select_frames(path, intervals, progress, frame_limit=frame_limit,
                                         require_constant_rate=require_constant_rate)
    final_end = max(end for _, end in intervals.values())
    by_frame = {i: (t, name) for name, frames in targets.items() for i, t in frames}
    segments: dict[str, list[FramePose]] = {name: [] for name in intervals}
    for frame_id, image in replay_frames(path, by_frame):
        timestamp_s, name = by_frame[frame_id]
        height, width = image.shape[:2]
        landmarks = estimator.estimate(image, timestamp_s * 1000)
        error = getattr(estimator, "last_error", None)
        segments[name].append(FramePose(
            frame_id=frame_id, timestamp_s=timestamp_s, width=width, height=height,
            landmarks=None if error else landmarks, error=error,
            world_landmarks=None if error else getattr(estimator, "last_world_landmarks", None),
        ))
        if progress is not None and frame_id % 10 == 0:
            progress(timestamp_s / final_end)
    for name, frames in segments.items():
        if not any(frame.landmarks for frame in frames):
            warnings.append(f"Interval {name!r} has no usable pose detections.")
    if progress is not None:
        progress(1.0)
    return VideoResult(segments, warnings)


def select_frames(path, intervals, progress=None, *, frame_limit=None, require_constant_rate=False):
    """Select source IDs and timestamps once, before running any model."""
    with _capture(path) as capture:
        info = _metadata(capture)
        if info.duration_s > MAX_DURATION_S:
            raise ValueError(f"Video exceeds the {MAX_DURATION_S}-second nominal duration limit.")
        ordered = _ordered_intervals(intervals, info.duration_s)
        if progress is not None:
            progress(0.0)
        timestamps, warnings = _scan_timestamps(capture, info)
    if timestamps[-1] >= info.duration_s:
        warnings.append('動画の最終フレーム時刻が公称の長さ以上です。区間の選択にはデコード時刻を使用します。')
    if require_constant_rate and (any(w.startswith("Variable frame rate") for w in warnings)
                                  or timestamps[-1] >= info.duration_s):
        raise ValueError("Video timing differs from the nominal frame rate or duration. Convert to constant frame rate (CFR) and try again.")
    final_end = ordered[-1][1]
    if len(timestamps) < info.frame_count:
        if final_end > timestamps[-1]:
            raise ValueError("Decoding ended before the selected intervals were fully covered. Try converting the complete clip to MP4.")
        warnings.append("Decoding ended before the nominal frame count; selected intervals precede that point.")
    targets = {name: [] for name in intervals}
    interval_index = 0
    for frame_id, timestamp_s in enumerate(timestamps):
        if timestamp_s >= final_end:
            break
        while timestamp_s >= ordered[interval_index][1]:
            interval_index += 1
        start, _, name = ordered[interval_index]
        if timestamp_s >= start:
            targets[name].append((frame_id, timestamp_s))
    for name, frames in targets.items():
        if not frames:
            raise ValueError(f"Interval {name!r} contains no decoded frames.")
    by_frame = {i: (t, name) for name, frames in targets.items() for i, t in frames}
    limit = MAX_INFERENCE_FRAMES if frame_limit is None else min(MAX_INFERENCE_FRAMES, frame_limit)
    if len(by_frame) > limit:
        raise ValueError(f"Selected intervals exceed the remaining {limit:,}-frame inference limit. Shorten the intervals.")
    return info, targets, warnings


def replay_frames(path, frame_ids):
    """Sequential replay without imprecise seeking; yield BGR arrays in source order."""
    by_frame = set(frame_ids)
    with _capture(path) as capture:
        for frame_id in range(max(by_frame) + 1):
            if frame_id not in by_frame:
                if not capture.grab():
                    raise ValueError(f"Failed to replay video at frame {frame_id}.")
                continue
            ok, image = capture.read()
            if not ok or image is None or not image.size:
                raise ValueError(f"Failed to decode selected frame {frame_id}.")
            yield frame_id, image


def fetch_frame(path: str | PathLike[str], frame_id: int) -> ndarray:
    """Return the exact BGR frame by zero-based decode order, without seeking."""
    if not 0 <= frame_id < MAX_DECODED_FRAMES:
        raise ValueError(f"Frame ID must be between 0 and {MAX_DECODED_FRAMES - 1:,}.")
    with _capture(path) as capture:
        for _ in range(frame_id):
            if not capture.grab():
                raise ValueError(f"Video has no decodable frame with ID {frame_id}.")
        ok, image = capture.read()
        if not ok or image is None or not image.size:
            raise ValueError(f"Video has no decodable frame with ID {frame_id}.")
        return image
