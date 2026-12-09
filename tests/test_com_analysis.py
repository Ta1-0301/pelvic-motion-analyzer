"""Synthetic geometry, timing and export tests; no human measurement claims."""
import csv
from dataclasses import replace
import json
import math

import pytest

from pose_estimator import Landmark
from src.anthropometric_model import MODELS, segment_model
from src.center_of_mass import estimate_body, weighted_com
from src.com_analysis import Trial, analyze_trial, trial_cycles, trial_summary
from src.com_comparison import compare_trials
from src.com_export import FILES, list_com_runs, save_com_run
from src.data_export import create_session
from src.gait_cycle_detector import parse_boundaries
from src.posture_analysis import FramePose
from src.vertical_oscillation import Calibration, FilterSettings, filter_heights, height_range, potential_energy


def poses(*, width=320, height=240, flip=False, frames=101, offset=0., missing_frame=None):
    geometry = {2: (.51, .13), 5: (.52, .13), 11: (.49, .24), 12: (.53, .25),
                13: (.40, .33), 14: (.60, .35), 15: (.49, .38), 16: (.63, .39),
                19: (.52, .40), 20: (.66, .41), 23: (.48, .48), 24: (.52, .49),
                25: (.45, .64), 26: (.55, .65), 27: (.46, .81), 28: (.54, .82),
                29: (.43, .85), 30: (.52, .86), 31: (.50, .86), 32: (.59, .87)}
    out = []
    for i in range(frames):
        phase = i * (2 * math.pi / 25)
        dy = .03 * math.cos(2 * phase) + offset
        raw = [None] * 33
        for index, (x, y) in geometry.items():
            if index in (25, 27, 29, 31):
                x += .1 * math.sin(phase)
            if index in (26, 28, 30, 32):
                x -= .1 * math.sin(phase)
            raw[index] = Landmark(1-x if flip else x, y + dy, 0., .95, .95)
        if i == missing_frame:
            raw[20] = Landmark(.4, .4, 0., .99, .03)
        out.append(FramePose(i, i/30, width, height, raw))
    return out


def trial(c='N', **kwargs):
    values = dict(condition=c, trial_order='NAP'.index(c) + 1, treadmill_speed_kmh=10., incline_percent=0.,
                  duration_seconds=360., analysis_start_seconds=0., analysis_end_seconds=3.5, footwear='fixture',
                  rest_duration_seconds=120., side='left', facing='right', source='synthetic')
    return Trial(**(values | kwargs))


def analyzed(data=None, t=None, **opts):
    return analyze_trial(poses() if data is None else data, t or trial(), model=MODELS[0], **opts)


@pytest.mark.parametrize('m', MODELS)
def test_model_mass_and_table_values(m):
    s = segment_model(m)
    assert len(s) == 14 and sum(x.mass_fraction for x in s) == pytest.approx(1.)
    assert s[1].fraction_from_origin == (.3782 if m.endswith('female') else .431)
    assert next(x for x in s if x.name == 'right_hand').fraction_from_origin == (.3427 if m.endswith('female') else .3624)


def test_weighted_com_and_colocated_segments():
    model = segment_model(MODELS[1])
    positions = dict.fromkeys((s.name for s in model), (4., 2.))
    assert weighted_com(positions, model) == pytest.approx((4., 2.))
    positions['trunk'] = (10., -2.)
    assert weighted_com(positions, model) == pytest.approx((4. + .4346*6, 2. - .4346*4))
    del positions['left_foot']
    assert weighted_com(positions, model) is None


def test_missing_bilateral_major_segment_keeps_hip_independent():
    out = analyzed(poses(missing_frame=9))
    row = out.trajectory[9]
    assert row['estimated_com_height'] is None and row['hip_midpoint_height'] is not None
    assert row['missing_segments'] == ('right_hand',) and not row['valid']
    a = estimate_body({23: (4., 5.), 24: (6., 7.)}, segment_model(MODELS[0]))
    assert not a.segments and a.com is None and a.hip == (5., 6.)
    empty = analyzed([replace(p, landmarks=None, error='test error') for p in poses(frames=8)])
    assert trial_summary(empty, [])['valid_frame_ratio'] == 0.
    assert empty.trajectory[0]['quality_flag'] == 'inference_error'


def test_vertical_translation_resolution_and_mirror():
    ref = analyzed()
    translated = analyzed(poses(offset=.07))
    resized = analyzed(poses(width=640, height=480))
    mirrored = analyzed(poses(flip=True), trial(facing='left'))
    for a,b,c,d in zip(ref.trajectory, translated.trajectory, resized.trajectory, mirrored.trajectory):
        assert b['estimated_com_height'] - a['estimated_com_height'] == pytest.approx(-.07*240)
        assert a['normalized_com_height'] == pytest.approx(c['normalized_com_height'])
        assert a['estimated_com_height'] == pytest.approx(d['estimated_com_height'])
        assert a['estimated_com_x'] + d['estimated_com_x'] == pytest.approx(320.)
    assert mirrored.candidates == ref.candidates
    assert [c['vertical_oscillation'] for c in trial_cycles(mirrored, mirrored.candidates)] == pytest.approx(
        [c['vertical_oscillation'] for c in trial_cycles(ref, ref.candidates)])


def test_gait_candidates_and_manual_boundaries_distinguish_steps_from_cycles():
    a = analyzed()
    assert a.candidates == (6, 31, 56, 81)
    cycles = trial_cycles(a, a.candidates)
    s = trial_summary(a, cycles)
    assert s['estimated_steps_in_valid_timing_cycles'] == 6 and s['cadence_spm'] == pytest.approx(144)
    assert s['valid_cycle_count'] == 3 and s['com_vertical_oscillation_std'] == pytest.approx(0., abs=.01)
    boundaries = parse_boundaries('6, 32\n56')
    assert len(trial_cycles(a, boundaries)) == 2
    for bad in ((6, 6), (6, 401), (6, -1)):
        with pytest.raises(ValueError):
            trial_cycles(a, bad)
    with pytest.raises(ValueError):
        parse_boundaries('6.5 31')


def test_no_gap_bridging_in_filter_or_cycle():
    assert filter_heights([0, 1, None, 0, 0, 0], [i/30 for i in range(6)], FilterSettings('savgol')) == [0, 1, None, 0, 0, 0]
    a = analyzed(poses(missing_frame=21), filters=FilterSettings('savgol'))
    missing, valid = trial_cycles(a, (6, 31, 56))
    assert not missing['valid'] and missing['quality_flag'] == 'missing_com' and valid['valid']
    assert missing['hip_vertical_oscillation'] is not None
    dropped = analyzed([x for x in poses() if x.frame_id != 21])
    assert trial_cycles(dropped, (6, 31))[0]['quality_flag'] == 'invalid_timing'
    assert height_range([0, 2, -1, 3]) == (3, -1, 4)
    assert height_range([0, None]) == (None, None, None)
    raw = [0, 0, 5, 0, 0]
    assert filter_heights(raw, [0., .033, .066, .15, .183], FilterSettings('savgol')) == raw


def test_calibration_potential_energy_units():
    calibration = Calibration((0., 0.), (0., 200.), 1., 320, 240)
    assert calibration.scale == .005
    for points in [((0., 0.), (0., 0.)), ((0., 0.), (999., 0.))]:
        with pytest.raises(ValueError):
            Calibration(*points, 1., 320, 240)
    with pytest.raises(ValueError, match='校正フレーム'):
        analyzed(poses(width=640, height=480), calibration=calibration)
    frames = poses()
    frames[-1] = poses(width=640, height=480)[-1]
    with pytest.raises(ValueError, match='解像度が一定'):
        analyzed(frames)
    raw = analyzed(mass_kg=51.)
    metric = analyzed(calibration=calibration, mass_kg=51.)
    norm = analyzed(calibration=calibration)
    raw_cycle, = trial_cycles(raw, (6, 31))
    scaled_cycle, = trial_cycles(metric, (6, 31))
    specific, = trial_cycles(norm, (6, 31))
    assert raw_cycle['vertical_oscillation_unit'] == 'px'
    assert raw_cycle['potential_energy_change_j_per_kg'] is raw_cycle['potential_energy_change_j'] is None
    assert scaled_cycle['vertical_oscillation_unit'] == 'cm'
    assert scaled_cycle['vertical_oscillation'] == pytest.approx(raw_cycle['vertical_oscillation'] * .5)
    assert scaled_cycle['potential_energy_change_j_per_kg'] == pytest.approx(9.81 * scaled_cycle['vertical_oscillation'] / 100)
    assert scaled_cycle['potential_energy_change_j'] == pytest.approx(51 * scaled_cycle['potential_energy_change_j_per_kg'])
    assert specific['potential_energy_change_j'] is None
    assert potential_energy(.1, 60.) == pytest.approx((.981, 58.86))


def test_baseline_trunk_delta_has_no_effect_on_running_com():
    baseline = dict(baseline_id='fixture', side='left', facing='right', trunk_angle_deg=5.)
    result = analyzed(baseline=baseline)
    row = result.trajectory[0]
    assert row['baseline_trunk_delta_deg'] == pytest.approx(row['trunk_angle_deg'] - 5)
    assert row['estimated_com_height'] == analyzed().trajectory[0]['estimated_com_height']
    with pytest.raises(ValueError):
        analyzed(baseline=baseline | {'side': 'right'})


def test_comparison_signed_deltas_and_no_incompatible_comparison():
    a = analyzed()
    base = trial_summary(a, trial_cycles(a, a.candidates))
    records = {c: base | dict(trial_order=i+1, com_vertical_oscillation_mean=v)
               for i,(c,v) in enumerate(zip('NAP', (8., 5., 10.)))}
    rows, notes = compare_trials(records, matched_setup=True, same_dimensions=True)
    match = rows[0]
    assert not notes and (match['A_minus_N'], match['P_minus_N'], match['A_minus_P']) == (-3., 2., -5.)
    rows, notes = compare_trials(records, matched_setup=True, same_dimensions=True, duplicate_measurement=True)
    assert rows[0]['A_minus_N'] is None and any('同一の動画' in text for text in notes)
    assert compare_trials(records, matched_setup=True, same_dimensions=False)[0][0]['A_minus_N'] is None
    records['A'] |= dict(height_unit='cm')
    row = compare_trials(records, matched_setup=True, same_dimensions=True)[0][0]
    assert row['unit'] == 'mixed' and row['A_minus_N'] is None
    records['A'] |= dict(source='measurement_video')
    assert any('データ種別' in text for text in compare_trials(records, matched_setup=True, same_dimensions=True)[1])
    records['A'] |= dict(source='synthetic', treadmill_speed_kmh=11.)
    assert any('速度' in text for text in compare_trials(records, matched_setup=True, same_dimensions=True)[1])


def test_export_header_missing_provenance_and_repeat(tmp_path):
    s = create_session(tmp_path, 'P12', '2026-12-10', 'fixture')
    a = analyzed(poses(frames=42, missing_frame=10))
    cycles = trial_cycles(a, (6, 31))
    options = dict(analyses={'N': a}, cycles={'N': cycles}, summaries={'N': trial_summary(a, cycles)}, comparison=[],
                   provenance={'N': dict(used_boundary_frame_ids=[6,31])},
                   model_info=dict(model_name='fixture', model_version='none'), matched_setup=False)
    first = save_com_run(tmp_path, s['session_id'], **options)
    second = save_com_run(tmp_path, s['session_id'], **options)
    assert first != second and set(list_com_runs(tmp_path, s['session_id'])) == {first, second}
    assert {p.name for p in first.iterdir()} == set(FILES)
    with (first / 'pose_landmarks.csv').open(encoding='utf-8-sig', newline='') as src:
        rows = list(csv.DictReader(src))
        assert len(rows) == 42 * 33 and rows[10*33+20]['validity'] == 'False' and rows[0]['participant_id'] == 'P12'
    with (first / 'gait_cycles.csv').open(encoding='utf-8-sig', newline='') as src:
        row, = list(csv.DictReader(src))
        assert row['valid'] == 'False' and row['potential_energy_change_j_per_kg'] == '' and row['vertical_oscillation'] == ''
    metadata = json.loads((first / 'session_metadata.json').read_text(encoding='utf-8'))
    assert metadata['trials']['N']['source'] == 'synthetic' and metadata['trials']['N']['camera_calibration'] is None
    assert metadata['trials']['N']['used_boundary_frame_ids'] == [6, 31] and metadata['gravity_m_per_s2'] == 9.81
    assert '09' not in metadata['measurement_date'] and 'de Leva' in metadata['anthropometric_reference']
