from copy import deepcopy
from hashlib import sha256
import math
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from pose_estimator import Landmark
from src import running_heart_rate_video as form, video_processor
from src.posture_analysis import FramePose
from src.reference_analysis import ReferenceSettings


SETTINGS = ReferenceSettings('right', 'left', full_body_confirmed=True, level_confirmed=True)
FORM_KEYS = {'frame_id', 'video_timestamp_ms', 'trunk_angle_deg', 'hip_relative_position',
             'hip_displacement_percent', 'pelvic_obliquity_deg', 'pose_quality'}


def _points(*, missing=(), right_hip=(.62, .55, .8)):
    points = [None] * 33
    for index, x, y in ((11, .55, .2), (23, .5, .5), (25, .5, .65),
                        (27, .5, .8), (29, .4, .85), (31, .5, .85)):
        if index not in missing:
            points[index] = Landmark(x, y, .1, .95, .9)
    if right_hip is not None:
        x, y, score = right_hip
        points[24] = Landmark(x, y, .1, 1., score)
    return points


@pytest.fixture
def assets(tmp_path):
    clip, model = tmp_path / 'sample.mp4', tmp_path / 'model.task'
    clip.write_bytes(b'video bytes')
    model.write_bytes(b'model bytes')
    return clip, model


def _estimator(monkeypatch, detections):
    estimator = Mock(spec=['estimate', 'close', 'last_error'])
    estimator.last_error = None
    estimator.estimate.side_effect = detections
    constructor = Mock(return_value=estimator)
    monkeypatch.setattr(form, 'PoseEstimator', constructor)
    return constructor, estimator


def _decoder(monkeypatch, timestamps):
    image = np.zeros((80, 100, 3), dtype=np.uint8)
    scan, replay = Mock(), Mock()
    scan.isOpened.return_value = replay.isOpened.return_value = True
    scan.grab.side_effect = [True] * len(timestamps) + [False]
    replay.grab.return_value = True
    replay.read.return_value = (True, image)
    stamps = iter(timestamps)
    metadata = {cv2.CAP_PROP_FPS: 10, cv2.CAP_PROP_FRAME_WIDTH: 100,
                cv2.CAP_PROP_FRAME_HEIGHT: 80, cv2.CAP_PROP_FRAME_COUNT: len(timestamps)}
    scan.get.side_effect = lambda prop: next(stamps) if prop == cv2.CAP_PROP_POS_MSEC else metadata[prop]
    monkeypatch.setattr(video_processor.cv2, 'VideoCapture', Mock(side_effect=[scan, replay]))
    return scan, replay


@pytest.mark.parametrize(('pts', 'warning', 'expected_ms'), [
    ([500, 570, 710, 815, 900], 'VFR', [70, 210, 315, 400]),
    ([0, 0, 0, 0, 0], 'fallback', [100, 200, 300, 400]),
])
def test_side_uses_source_time_and_keeps_independent_metrics(monkeypatch, assets, pts, warning, expected_ms):
    scan, replay = _decoder(monkeypatch, pts)
    constructor, estimator = _estimator(monkeypatch, [_points(), _points(missing=(27,)),
                                                      _points(missing=(11,)), None])
    clip, model = assets
    progress = []
    metadata, rows, landmarks = form.analyze_running_video(clip, SETTINGS, (.05, .45), model,
                                                          progress=progress.append)

    assert [row['frame_id'] for row in rows] == [1, 2, 3, 4]
    assert [row['video_timestamp_ms'] for row in rows] == pytest.approx(expected_ms)
    assert [call.args[1] for call in estimator.estimate.call_args_list] == pytest.approx(expected_ms)
    assert progress[0] == 0 and progress[-1] == 1
    assert any(warning in text for text in metadata['warnings'])
    assert rows[0]['trunk_angle_deg'] == pytest.approx(math.degrees(math.atan2(5, 24)))
    assert rows[0]['hip_relative_position'] == pytest.approx(5 / 24)
    assert rows[1]['hip_relative_position'] is None and rows[1]['trunk_angle_deg'] is not None
    assert rows[2]['trunk_angle_deg'] is None and rows[2]['hip_relative_position'] is not None
    assert rows[3]['trunk_angle_deg'] is rows[3]['hip_relative_position'] is None
    assert rows[3]['pose_quality'] == 0
    assert all(row.keys() == FORM_KEYS for row in rows)
    assert all(row['hip_displacement_percent'] is row['pelvic_obliquity_deg'] is None for row in rows)
    assert len(landmarks) == 4 * 33
    hip = landmarks[23]
    assert hip['frame_id'] == 1 and hip['landmark_id'] == 23 and hip['valid']
    assert hip['timestamp_s'] == pytest.approx(expected_ms[0] / 1000)
    assert not any(point['valid'] for point in landmarks[-33:])
    assert metadata['sha256'] == metadata['source_sha256'] == metadata['video_id'] == sha256(clip.read_bytes()).hexdigest()
    assert metadata['selected_interval_s'] == (.05, .45) and metadata['view'] == 'side'
    assert metadata['model']['sha256'] == sha256(model.read_bytes()).hexdigest()
    assert metadata['settings']['confidence'] == SETTINGS.confidence
    assert set(clip.parent.iterdir()) == {clip, model}
    constructor.assert_called_once_with(model, confidence=SETTINGS.confidence)
    estimator.close.assert_called_once_with()
    scan.release.assert_called_once_with()
    replay.release.assert_called_once_with()


def test_rear_is_unsigned_pixel_plane_and_requires_both_usable_hips(monkeypatch, assets):
    detections = [_points(), _points(right_hip=(.38, .45, .8)), _points(right_hip=(.62, .55, .3)),
                  _points(missing=(23,)), _points(right_hip=(1.1, .55, .8)),
                  _points(right_hip=(.51, .55, .8)), _points(right_hip=(.62, .5, .8))]
    frames = [FramePose(i, i / 10, 100, 80, points) for i, points in enumerate(detections)]
    frames.append(FramePose(7, .7, 100, 80, detections[0], error='inference failed'))
    _estimator(monkeypatch, [])
    monkeypatch.setattr(form, 'process_video', Mock(return_value=video_processor.VideoResult({'run': frames}, [])))
    side_analysis = Mock(side_effect=AssertionError('rear must not run side analysis'))
    monkeypatch.setattr(form, 'analyze_sample', side_analysis)
    clip, model = assets
    metadata, rows, landmarks = form.analyze_running_video(clip, SETTINGS, (0, .8), model, view='rear')

    tilt = math.degrees(math.atan2(4, 12))
    assert [row['pelvic_obliquity_deg'] for row in rows[:2]] == pytest.approx([tilt, tilt])
    assert [row['pelvic_obliquity_deg'] for row in rows[2:]] == [None, None, None, None, 0., None]
    assert [row['pose_quality'] for row in rows] == [.8, .8, 0., 0., 0., 0., .8, 0.]
    assert all(row.keys() == FORM_KEYS for row in rows)
    assert all(row['trunk_angle_deg'] is row['hip_relative_position'] is row['hip_displacement_percent'] is None
               for row in rows)
    assert len(landmarks) == 33 * len(frames)
    assert all(point['z'] is None and not any(key.startswith('world_') for key in point) for point in landmarks)
    assert landmarks[24]['valid'] and not landmarks[2 * 33 + 24]['valid']
    assert metadata['view'] == 'rear' and metadata['warnings']


def test_estimator_closes_on_bad_video(monkeypatch, assets):
    _decoder(monkeypatch, [500, 570, 570])
    _, estimator = _estimator(monkeypatch, [])
    clip, model = assets
    with pytest.raises(ValueError, match='nonmonotonic'):
        form.analyze_running_video(clip, SETTINGS, (0, .3), model)
    estimator.estimate.assert_not_called()
    estimator.close.assert_called_once_with()


def test_saved_comparison_maps_raw_values_without_changing_legacy_rows():
    saved = {
        'metadata': {'image_type': 'running_video', 'source_sha256': 'abc', 'comparison_id': 'comparison-1',
                     'selected_interval_s': [.1, .5], 'warnings': ['test']},
        'frames': [
            {'frame_id': 3, 'timestamp_s': .125, 'comparison_trunk_angle': -4., 'delta_trunk_angle': 8.,
             'comparison_hip_position': .12, 'hip_displacement_percent': 0., 'comparison_pelvic_angle': 12.,
             'comparison_pose_quality_score': .8, 'quality_score': .3},
            {'frame_id': 4, 'timestamp_s': .25, 'comparison_pose_quality_score': 0., 'cadence_spm': 172.},
        ],
    }
    original = deepcopy(saved)
    metadata, rows = form.from_reference_comparison(saved)
    assert rows == [
        dict(frame_id=3, video_timestamp_ms=125., trunk_angle_deg=-4., hip_relative_position=.12,
             hip_displacement_percent=0., pelvic_obliquity_deg=None, pose_quality=.8),
        dict(frame_id=4, video_timestamp_ms=250., trunk_angle_deg=None, hip_relative_position=None,
             hip_displacement_percent=None, pelvic_obliquity_deg=None, pose_quality=0., cadence_spm=172.),
    ]
    assert metadata['view'] == 'side' and metadata['video_id'] == metadata['sha256'] == 'abc'
    assert metadata['comparison_id'] == 'comparison-1'
    metadata['warnings'].append('new')
    assert saved == original
    with pytest.raises(ValueError, match='running video'):
        form.from_reference_comparison({'metadata': {'image_type': 'photo'}, 'frames': []})
