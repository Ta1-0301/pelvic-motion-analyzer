"""Versioned, session-scoped COM outputs; never persist the original videos."""
from dataclasses import asdict
import csv
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from .anthropometric_model import REFERENCE, SOURCE, segment_model
from .center_of_mass import projected_landmarks
from .com_analysis import METHOD_VERSION
from .data_export import _csv_cell, _published_children, csv_bytes, json_bytes, load_session
from .gait_cycle_detector import MAX_CYCLE_S, METHOD, MIN_CYCLE_S, PROMINENCE_OF_IMAGE_HEIGHT
from .reference_store import _publish, _record_id
from .vertical_oscillation import G

IDS = 'participant_id session_id condition'
LANDMARK_FIELDS = (IDS + ' frame_id timestamp_ms landmark_id x y z visibility presence validity x_px y_px quality_flag').split()
TRAJECTORY_FIELDS = (IDS + ' frame_id timestamp_ms hip_midpoint_x hip_midpoint_y estimated_com_x estimated_com_y '
                     'estimated_com_height height_unit normalized_com_height filtered_com_height hip_midpoint_height '
                     'filtered_hip_height valid quality_flag usable_segments missing_segments image_width image_height '
                     'gait_signal trunk_angle_deg hip_relative_position baseline_trunk_delta_deg').split()
CYCLE_FIELDS = (IDS + ' cycle_id cycle_start_ms cycle_end_ms start_frame_id end_frame_id cycle_duration_s com_max_height '
                'com_min_height vertical_oscillation vertical_oscillation_unit hip_vertical_oscillation '
                'potential_energy_change_j_per_kg potential_energy_change_j valid timing_valid quality_flag').split()
SUMMARY_FIELDS = (IDS + ' trial_order treadmill_speed_kmh com_vertical_oscillation_mean com_vertical_oscillation_std '
                  'com_vertical_oscillation_median hip_vertical_oscillation_mean potential_energy_change_j_per_kg '
                  'potential_energy_change_j trunk_angle_mean_deg hip_relative_position_mean cadence_spm valid_frame_ratio '
                  'height_unit condition_instruction baseline_trunk_delta_mean_deg mean_cycle_duration_s '
                  'estimated_steps_in_valid_timing_cycles missing_frame_count frame_count candidate_cycle_count '
                  'valid_cycle_count incline_percent duration_seconds analysis_start_seconds analysis_end_seconds '
                  'camera_view side facing footwear rest_duration_seconds source').split()
COMPARISON_FIELDS = ('participant_id metric_name N_value A_value P_value A_minus_N P_minus_N A_minus_P unit N_unit A_unit P_unit').split()
FILES = ('pose_landmarks.csv', 'com_trajectory.csv', 'gait_cycles.csv', 'trial_summary.csv',
         'condition_comparison.csv', 'session_metadata.json')


def _tagged(rows, session, condition):
    for row in rows:
        yield row | dict(participant_id=session['participant_id'], session_id=session['session_id'], condition=condition)


def _landmark_rows(result):
    for pose in result.poses:
        _, rows = projected_landmarks(pose, result.confidence)
        for row in rows:
            yield row | dict(frame_id=pose.frame_id, timestamp_ms=pose.timestamp_s * 1000)


def _calibration(value):
    return (asdict(value) | dict(pixel_length_px=value.pixel_length, scale_m_per_px=value.scale)) if value else None


def list_com_runs(root, session_id):
    load_session(root, session_id)
    return _published_children(Path(root) / session_id, 'com-')


def save_com_run(root, session_id, *, analyses, cycles, summaries, comparison, provenance, model_info, matched_setup,
                 comparison_warnings=()):
    session = load_session(root, session_id)
    if not analyses or any(c != a.trial.condition for c, a in analyses.items()) or not (
            set(analyses) == set(cycles) == set(summaries) == set(provenance)):
        raise ValueError('保存対象の条件・周期・測定由来が一致しません。')
    now = datetime.now(timezone.utc)
    destination = Path(root) / session_id / _record_id('com', now)
    metadata = dict(participant_id=session['participant_id'], session_id=session_id, run_id=destination.name,
        measurement_date=session['measurement_date'], saved_at_utc=now.isoformat(), software_version=METHOD_VERSION,
        schema_version=1, **model_info, anthropometric_reference=REFERENCE, anthropometric_original_copy=SOURCE,
        anthropometric_model={c: r.model for c, r in analyses.items()},
        segment_parameters={m: [asdict(s) for s in segment_model(m)] for m in {r.model for r in analyses.values()}},
        coordinate_system=dict(landmarks='normalized image x,y; z is relative model depth (not metres)',
                               trajectory='decoded frame pixels, origin top-left; height=-y, not above ground',
                               normalized_com_height='height in px divided by decoded image height',
                               world_landmarks='not used or exported; not an absolute COM'),
        calibration_method='two points on known object in runner plane, isotropic scalar; no perspective/roll correction',
        calibration_scale={c: r.calibration.scale if r.calibration else None for c, r in analyses.items()},
        filter_settings={c: r.filters.metadata() for c, r in analyses.items()},
        gait_cycle_detection_method=dict(method=METHOD, min_cycle_s=MIN_CYCLE_S, max_cycle_s=MAX_CYCLE_S,
                                         prominence_image_height_ratio=PROMINENCE_OF_IMAGE_HEIGHT,
                                         max_gap='1.75 times median frame interval',
                                         cycle_extrema='both boundaries inclusive; require every COM frame valid',
                                         pitch='120 / mean of timing-valid same-side cycle durations'),
        gravity_m_per_s2=G, matched_setup=matched_setup, comparison_warnings=list(comparison_warnings),
        dependency_versions={name: version(name) for name in ('mediapipe', 'opencv-contrib-python', 'scipy', 'numpy')},
        trials={c: asdict(a.trial) | dict(camera_calibration=_calibration(a.calibration), mass_kg=a.mass_kg,
                baseline=a.baseline, confidence=a.confidence, automatic_boundary_frame_ids=a.candidates, **provenance[c])
                for c, a in analyses.items()},
        purpose='descriptive 2D estimates; not metabolic cost, running economy or mechanical energy loss')
    with _publish(destination) as pending:
        # Stream large landmark matrices without retaining a list of rows per run.
        with (pending / FILES[0]).open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(LANDMARK_FIELDS)
            for c, result in analyses.items():
                writer.writerows([_csv_cell(row.get(k)) for k in LANDMARK_FIELDS]
                                 for row in _tagged(_landmark_rows(result), session, c))
        for name, fields, rows_for in ((FILES[1], TRAJECTORY_FIELDS, lambda c: analyses[c].trajectory),
                                       (FILES[2], CYCLE_FIELDS, lambda c: cycles[c]),
                                       (FILES[3], SUMMARY_FIELDS, lambda c: [summaries[c]])):
            (pending / name).write_bytes(csv_bytes((r for c in analyses for r in _tagged(rows_for(c), session, c)), fields))
        (pending / FILES[4]).write_bytes(csv_bytes((r | {'participant_id': session['participant_id']} for r in comparison), COMPARISON_FIELDS))
        (pending / FILES[5]).write_bytes(json_bytes(metadata))
    return destination
