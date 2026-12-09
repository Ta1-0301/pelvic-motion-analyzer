import math

import pytest

from pose_estimator import Landmark
from src.posture_analysis import FramePose
from src.reference_analysis import (ReferenceSettings, aggregate_baseline, analyze_sample,
                                    compare_running, compare_sample, marker_angle)


def sample(*, dx=0, width=1000, height=800, scale=1., facing='right', invalid=(), empty=False, markers=None):
    # Build pixel-space geometry first; widths and heights may scale independently.
    landmarks = [None] * 33
    for i, x, y in [(11, 580 + dx, 170), (23, 500 + dx, 390), (25, 500, 550),
                    (27, 500, 710), (29, 460, 735), (31, 540, 735)]:
        x, y = (x - 500) * scale + width / 2, (y - 750) * scale + height * .94
        if facing == 'left':
            x = width - x
        landmarks[i] = Landmark(x / width, y / height, .1, .2 if i in invalid else .97, .98)
    return analyze_sample(FramePose(0, 0., width, height, None if empty else landmarks),
                          ReferenceSettings(facing, 'left'), markers=markers)


def test_matching_image_zero_and_replace_baseline():
    neutral = sample()
    shifted = sample(dx=15)
    orig = aggregate_baseline([neutral])
    row = compare_sample(orig, neutral)
    assert row['hip_displacement_percent'] == pytest.approx(0)
    assert row['delta_trunk_angle'] == pytest.approx(0)
    assert row['delta_pelvic_angle'] is None
    assert compare_sample(orig, shifted)['hip_displacement_percent'] > 0
    alternative = aggregate_baseline([shifted])
    assert compare_sample(alternative, shifted)['hip_displacement_percent'] == 0
    assert compare_sample(alternative, neutral)['hip_displacement_percent'] < 0
    assert neutral['metrics']['trunk_angle_deg'] == pytest.approx(math.degrees(math.atan2(80, 220)))


@pytest.mark.parametrize('facing,w,h,scale', [('left', 1000, 800, 1), ('right', 2000, 1600, 2),
                                            ('left', 1400, 1000, .8), ('right', 500, 400, .5)])
def test_sign_and_distance_invariance(facing, w, h, scale):
    base = aggregate_baseline([sample()])
    expected = compare_sample(base, sample(dx=30))
    result = compare_sample(base, sample(dx=30, width=w, height=h, scale=scale, facing=facing))
    assert result['hip_displacement_percent'] == pytest.approx(expected['hip_displacement_percent'])
    assert result['comparison_trunk_angle'] == pytest.approx(expected['comparison_trunk_angle'])


def test_statistics_and_missing_markers():
    photos = [sample(dx=x) for x in (-10, 5, 30)]
    agg = aggregate_baseline(photos)
    assert agg['hip_relative_position'] == photos[1]['metrics']['hip_relative_position']
    assert agg['stats']['hip_relative_position']['stddev'] > 0
    assert agg['pelvic_angle_deg'] is None
    assert 'pelvic_angle_deg' in agg['stats'] and agg['stats']['pelvic_angle_deg']['count'] == 0
    marks = {'asis': [600, 420], 'psis': [500, 400]}
    ref_marks = {'asis': [600, 400], 'psis': [500, 400]}
    delta = compare_sample(aggregate_baseline([sample(markers=ref_marks)]), sample(markers=marks))
    expected = math.degrees(math.atan2(20, 100))
    assert delta['delta_pelvic_angle'] == pytest.approx(expected)
    assert marker_angle({'asis': [400, 420], 'psis': [500, 400]}, 1000, 800, 'left') == pytest.approx(expected)
    assert marker_angle(marks, 1000, 800, 'left') is None


def test_bad_detection_and_metric_specific_quality():
    baseline = aggregate_baseline([sample()])
    empty = sample(empty=True)
    assert len(empty['landmarks']) == 33 and not any(p['valid'] for p in empty['landmarks'])
    result = compare_sample(baseline, empty)
    assert result['delta_trunk_angle'] is result['hip_displacement_percent'] is None
    assert result['quality_score'] == 0
    ankle = compare_sample(baseline, sample(invalid=(27,)))
    assert ankle['hip_displacement_percent'] is None and ankle['delta_trunk_angle'] is not None
    assert 'ankle_unusable' in ankle['quality_flags']
    with pytest.raises(ValueError):
        aggregate_baseline([empty])
    with pytest.raises(ValueError):
        compare_sample(None, sample())


def test_running_missing_values_not_zero_or_labeled():
    ref = sample()
    points = [Landmark(*(lm[key] for key in ('x', 'y', 'z', 'visibility', 'presence')))
              if lm['valid'] else None for lm in ref['landmarks']]
    frames = [FramePose(i, i / 30, 1000, 800, points if i != 1 else None) for i in range(3)]
    rows, landmarks, stats = compare_running(aggregate_baseline([ref]), frames, ReferenceSettings('right', 'left'))
    assert [r['hip_displacement_percent'] for r in rows] == [0., None, 0.]
    assert all(r['posture'] is None for r in rows)
    assert len(landmarks) == 99
    stat = next(s for s in stats if s['metric'] == 'hip_displacement_percent')
    assert stat == {'metric': 'hip_displacement_percent', 'total_frames': 3, 'image_type': 'running_video',
                    'count': 2, 'mean': 0., 'min': 0., 'max': 0., 'stddev': 0., 'median': 0.}
