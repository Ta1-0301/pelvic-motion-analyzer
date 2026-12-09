"""Read-only running form sources for alignment with heart-rate recordings."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from hashlib import file_digest
from pathlib import Path

from pelvis_analyzer import calculate_pelvic_angle
from pose_estimator import PoseEstimator

from .posture_analysis import FramePose, _landmark
from .reference_analysis import ReferenceSettings, analyze_sample, setup_warnings, warning_text
from .reference_pipeline import _model_metadata
from .video_processor import inspect_video, process_video


def _frame_row(frame_id, timestamp_s, *, trunk=None, hip=None, displacement=None,
               obliquity=None, quality=None, cadence=None):
    row = dict(frame_id=frame_id, video_timestamp_ms=None if timestamp_s is None else timestamp_s * 1000,
               trunk_angle_deg=trunk, hip_relative_position=hip, hip_displacement_percent=displacement,
               pelvic_obliquity_deg=obliquity, pose_quality=quality)
    if cadence is not None:
        row['cadence_spm'] = cadence
    return row


def _rear_sample(frame: FramePose, confidence: float):
    points = [] if frame.error else frame.landmarks or []
    hips = (23, 24)
    rows, hip_scores = [], []
    for index in range(33):
        point = points[index] if index < len(points) else None
        values, score, issue = _landmark(point, frame.width, frame.height, confidence)
        if frame.error:
            issue = 'inference_error'
        elif issue is None and values['presence'] is None:
            issue = 'low_confidence'
        elif issue is None and index in hips:
            hip_scores.append(score)
        values['z'] = None  # Rear measurements and landmarks are 2D only.
        rows.append(dict(landmark_id=index, valid=issue is None, quality_flag=issue, **values))
    angle = None
    if len(hip_scores) == len(hips):
        angle = calculate_pelvic_angle(points[23], points[24], frame.width, frame.height, confidence)
    return angle, min(hip_scores) if angle is not None else 0.0, rows


def analyze_running_video(path, settings: ReferenceSettings, interval, model, *, view='side', progress=None):
    """Return metadata, form rows and flat landmark rows for a source-time interval.

    The interval is [start, end) in seconds from the start of the clip (None
    selects the whole clip). No baseline is needed and no results are saved.
    """
    if view not in ('side', 'rear'):
        raise ValueError("view must be 'side' or 'rear'.")
    if interval is None:
        interval = (0., inspect_video(path).duration_s)
    estimator = PoseEstimator(model, confidence=settings.confidence)
    try:
        video = process_video(path, {'run': interval}, estimator, progress=progress)
    finally:
        estimator.close()

    rows, landmarks, flags = [], [], set()
    previous = {}
    for frame in video.segments['run']:
        if view == 'side':
            sample = analyze_sample(frame, settings, previous=previous)
            metrics = sample['metrics']
            row = _frame_row(frame.frame_id, frame.timestamp_s, trunk=metrics['trunk_angle_deg'],
                             hip=metrics['hip_relative_position'], quality=sample['quality_score'])
            points = sample['landmarks']
            flags.update(sample['quality_flags'])
        else:
            angle, quality, points = _rear_sample(frame, settings.confidence)
            row = _frame_row(frame.frame_id, frame.timestamp_s, obliquity=angle, quality=quality)
            if frame.error:
                flags.add('inference_error')
        rows.append(row)
        landmarks.extend(dict(frame_id=frame.frame_id, timestamp_s=frame.timestamp_s, **point) for point in points)

    warnings = list(video.warnings) + warning_text(flags)
    if view == 'side':
        warnings.extend(setup_warnings(settings))
    else:
        if not settings.full_body_confirmed:
            warnings.append('全身が真後ろから写っているか未確認です。')
        if not settings.level_confirmed:
            warnings.append('カメラの水平が未確認です。画像の傾きは自動補正しません。')
        if any(row['pelvic_obliquity_deg'] is None for row in rows):
            warnings.append('左右の腰を計測できないフレームがあります。遮蔽や撮影角度を確認してください。')
    with Path(path).open('rb') as source:
        digest = file_digest(source, 'sha256').hexdigest()
    metadata = dict(image_type='running_video', view=view, video_id=digest, sha256=digest, source_sha256=digest,
                    selected_interval_s=tuple(interval), model=_model_metadata(model, 'VIDEO'),
                    settings=asdict(settings), warnings=warnings)
    return metadata, rows, landmarks


def from_reference_comparison(saved):
    """Adapt a loaded reference running comparison without modifying its export."""
    metadata = deepcopy(saved['metadata'])
    if metadata.get('image_type', 'running_video') != 'running_video':
        raise ValueError('Expected a saved running video comparison.')
    digest = metadata.get('source_sha256')
    metadata.update(view='side', sha256=digest, video_id=digest)
    rows = [
        _frame_row(frame['frame_id'], frame['timestamp_s'],
                   trunk=frame.get('comparison_trunk_angle'), hip=frame.get('comparison_hip_position'),
                   displacement=frame.get('hip_displacement_percent'),
                   quality=frame.get('comparison_pose_quality_score', frame.get('quality_score')),
                   cadence=frame.get('cadence_spm'))
        for frame in saved['frames']
    ]
    return metadata, rows
