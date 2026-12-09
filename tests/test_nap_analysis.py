"""Synthetic coordinates verify geometry, abstention and counting, not field accuracy."""
from math import radians, tan

import numpy as np
import pytest

from pose_estimator import Landmark
from src.nap_analysis import (MARKER, POSE_ONLY, baseline_reference, classify, compare, fit_calibration,
                              marker_measurement, validation_statistics, video_rows)
from src.posture_analysis import FramePose
from src.reference_analysis import ReferenceSettings, aggregate_baseline, analyze_sample
from src.reference_pipeline import estimate_oriented


def pose(i=0, *, sign=1, weak=False):
    points = [Landmark(.4, .4, 0, .95, .95)] * 33
    for index, x, y in [(11, .5, .2), (23, .5, .45), (25, .52, .60), (27, .5, .8), (29, .46, .84), (31, .54, .84)]:
        points[index] = Landmark(x if sign == 1 else 1 - x, y, 0., .95, .1 if weak and index == 23 else .95)
    return FramePose(i, i / 30, 320, 240, points)


def entry(angle, label=None, *, sign=1, weak=False, blur=False, radius=.20):
    settings = ReferenceSettings('right' if sign == 1 else 'left', 'left')
    sample = analyze_sample(pose(sign=sign, weak=weak), settings, blurry=blur)
    marks = {'asis': (150 + sign * 100, 110 + 100 * tan(radians(angle))), 'psis': (150, 110)}
    return dict(sample=sample, label=label, placement=dict(confirmed=True, markers=marks, radius_px=radius))


def reference(rows=None):
    rows = rows or [entry(4.), entry(6.)]
    return {'aggregate': aggregate_baseline([row['sample'] for row in rows]), 'reference': baseline_reference(rows)}


def samples():
    return [entry(angle, label) for label, angles in {'N': [4, 6], 'A': [18, 20], 'P': [-14, -12]}.items() for angle in angles]


def run_compare(row, base, fit=None, mode=MARKER, comparable=True):
    return compare(base, row['sample'], row['placement'], fit, mode=mode, comparable=comparable,
                   trunk_tolerance=.5, hip_tolerance=.5)


@pytest.mark.parametrize('angle', [-17., 0., 17.])
def test_marker_sign_matches_both_facing_directions(angle):
    for sign in (1, -1):
        row = entry(angle, sign=sign)
        value, error, reason = marker_measurement(row['sample'], row['placement'])
        assert value == pytest.approx(angle)
        assert error > 0 and reason is None


def test_reference_delta_calibration_and_boundary():
    base = reference()
    assert base['reference']['angle'] == pytest.approx(5.)
    fit = fit_calibration(base['reference'], samples())
    assert fit['threshold_A'] > 0 and fit['threshold_P'] > 0 and fit['overlaps'] == []
    for angle, label in [(18, 'A'), (5, 'N'), (-13, 'P')]:
        row = run_compare(entry(angle, sign=-1), base, fit)
        assert row['baseline_pelvic_angle'] == pytest.approx(5.)
        assert row['delta_pelvic_angle'] == pytest.approx(angle - 5)
        assert row['predicted_label'] == label
    assert classify(fit['threshold_A'] + .1, .5, fit)[0] is None
    assert classify(-fit['threshold_P'], .1, fit)[0] is None
    assert classify(3, .1, fit)[0] is None  # Gap is not automatically N.


def test_insufficient_overlap_and_invalid_calibration():
    base = reference()['reference']
    with pytest.raises(ValueError, match='各2枚'):
        fit_calibration(base, samples()[:-1])
    with pytest.raises(ValueError, match='順序'):
        fit_calibration(base, [r | {'label': {'N': 'N', 'A': 'P', 'P': 'A'}[r['label']]} for r in samples()])
    fit = fit_calibration(base, samples() + [entry(5.8, 'A')])
    assert 'N/A' in fit['overlaps']
    assert classify(.8, .05, fit)[0] is None
    assert classify(13., .05, fit)[0] == 'A'


def test_quality_and_pose_only_can_never_generate_marker_angle():
    base = reference()
    fit = fit_calibration(base['reference'], samples())
    for row in (entry(18, weak=True), entry(18, blur=True), entry(18, radius=51), entry(18) | {'placement': None}):
        result = run_compare(row, base, fit)
        assert result['classification_status'] == 'abstain'
        assert result['comparison_pelvic_angle'] is result['delta_pelvic_angle'] is result['predicted_label'] is None
    assert run_compare(entry(18), base, fit, comparable=False)['predicted_label'] is None
    no_fit = run_compare(entry(18), base)
    assert no_fit['predicted_label'] is None and no_fit['delta_pelvic_angle'] == pytest.approx(13.)
    pose_result = run_compare(entry(18), base, fit, mode=POSE_ONLY)
    assert pose_result['predicted_label'] is pose_result['baseline_pelvic_angle'] is pose_result['comparison_pelvic_angle'] is None
    assert pose_result['threshold_A'] is None and '変化が小さい' in pose_result['reason']


def test_mirror_estimates_preserve_anatomical_id_and_input_pixels():
    class Estimator:
        def estimate(self, bgr):
            assert bgr[0, -1, 0] == 255
            return [Landmark(.2, .5, 1, .9, .8)]
    image = np.zeros((10, 20, 3), np.uint8)
    image[0, 0] = 255
    assert estimate_oriented(Estimator(), image, True) == [Landmark(.75, .5, 1, .9, .8)]


def test_validation_with_wrong_prediction_abstention_and_empty_class():
    def row(truth, predicted, participant='P1', mode=MARKER):
        return dict(ground_truth_label=truth, predicted_label=predicted, participant_id=participant,
                    session_id=participant, mode=mode)
    assert validation_statistics([row('N', None, mode=POSE_ONLY)]) is None
    stats = validation_statistics([row('A', 'A'), row('N', 'A'), row('A', None, 'P2'), row(None, 'A')])
    assert stats['participants'] == 2 and stats['images'] == 3
    assert stats['accuracy'] == pytest.approx(1/3)
    assert stats['classified_accuracy'] == .5
    assert stats['abstention_rate'] == pytest.approx(1/3)
    assert stats['matrix'] == [{'actual': 'N', 'N': 0, 'A': 1, 'P': 0}, {'actual': 'A', 'N': 0, 'A': 1, 'P': 0},
                               {'actual': 'P', 'N': 0, 'A': 0, 'P': 0}]
    by_label = {r['label']: r for r in stats['classes']}
    assert by_label['A']['precision'] == by_label['A']['recall'] == by_label['A']['f1_score'] == .5
    assert by_label['A']['abstained'] == by_label['A']['incorrect_including_abstain'] == 1
    assert by_label['P']['precision'] is by_label['P']['recall'] is None


def test_video_manual_only_no_interpolation_and_interval_median():
    base = reference()
    fit = fit_calibration(base['reference'], samples())
    settings = ReferenceSettings('right', 'left', full_body_confirmed=True, level_confirmed=True, comparable_setup_confirmed=True)
    poses = [pose(), pose(1), pose(2), pose(3, weak=True)]
    placements = {0: entry(18)['placement'], 2: entry(-12)['placement'], 3: entry(18)['placement']}
    rows, stats = video_rows(poses, base, settings, placements, fit, {1: 'A'})
    assert [r['predicted_label'] for r in rows] == ['A', None, 'P', None]
    assert rows[1]['delta_pelvic_angle'] is rows[3]['delta_pelvic_angle'] is None
    assert rows[1]['ground_truth_label'] == 'A'
    assert stats['median_delta_deg'] == pytest.approx(-2.) and stats['valid_fraction'] == .5
    rows, stats = video_rows(poses, base, settings, placements, None)
    assert not any(r['predicted_label'] for r in rows) and stats['valid_angles'] == 2
