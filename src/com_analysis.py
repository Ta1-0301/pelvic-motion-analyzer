"""Side-view trial analysis; no heart-rate input or physiological interpretation."""
from dataclasses import asdict, dataclass
import math
from statistics import fmean, median, pstdev

from .anthropometric_model import segment_model
from .center_of_mass import estimate_body, projected_landmarks
from .gait_cycle_detector import candidate_frames, cycles_from_boundaries
from .reference_analysis import ReferenceSettings, SIDE_IDS, analyze_sample
from .vertical_oscillation import Calibration, FilterSettings, filter_heights, height_range, max_frame_gap, potential_energy

CONDITIONS = {'N': '自然なフォーム', 'A': '前傾意識条件', 'P': '後傾意識条件'}
METHOD_VERSION = 'com-2d-v1'
SOURCES = ('measurement_video', 'demo_video', 'synthetic')


@dataclass(frozen=True)
class Trial:
    condition: str
    trial_order: int
    treadmill_speed_kmh: float
    incline_percent: float
    duration_seconds: float
    analysis_start_seconds: float
    analysis_end_seconds: float
    footwear: str
    rest_duration_seconds: float
    side: str
    facing: str
    source: str
    camera_view: str = 'side'

    def __post_init__(self):
        values = (self.treadmill_speed_kmh, self.incline_percent, self.duration_seconds,
                  self.analysis_start_seconds, self.analysis_end_seconds, self.rest_duration_seconds)
        if (self.condition not in CONDITIONS or self.trial_order < 1 or self.source not in SOURCES
                or self.side not in SIDE_IDS or self.facing not in ('left', 'right') or self.camera_view != 'side'
                or not all(map(math.isfinite, values)) or self.treadmill_speed_kmh <= 0
                or not 0 <= self.analysis_start_seconds < self.analysis_end_seconds <= self.duration_seconds + 1e-8
                or self.rest_duration_seconds < 0):
            raise ValueError('試行条件、速度、走行時間、解析区間、休憩時間を確認してください。')


@dataclass
class TrialAnalysis:
    trial: Trial
    poses: list
    trajectory: list[dict]
    candidates: tuple[int, ...]
    calibration: Calibration | None
    model: str
    confidence: float
    filters: FilterSettings
    mass_kg: float | None
    baseline: dict | None


def analyze_trial(poses, trial: Trial, *, model: str, confidence: float = .5,
                  filters: FilterSettings = FilterSettings(), calibration: Calibration | None = None,
                  mass_kg: float | None = None, baseline: dict | None = None) -> TrialAnalysis:
    if not poses or not 0 < confidence <= 1:
        raise ValueError('解析フレームまたはランドマーク信頼度を確認してください。')
    times = [p.timestamp_s for p in poses]
    ids = [p.frame_id for p in poses]
    if not all(map(math.isfinite, times)) or any(a >= b for a, b in zip(times, times[1:])) or any(a >= b for a, b in zip(ids, ids[1:])):
        raise ValueError('フレームIDと時刻は昇順である必要があります。')
    dimensions = {(p.width, p.height) for p in poses}
    if len(dimensions) != 1 or min(next(iter(dimensions))) <= 0:
        raise ValueError('解像度が一定の動画を使用してください。')
    if calibration and dimensions != {(calibration.width, calibration.height)}:
        raise ValueError('解析フレームの解像度が校正フレームと一致しません。')
    potential_energy(None, mass_kg)  # Validate once even when every frame is missing.
    settings = ReferenceSettings(trial.facing, trial.side, confidence=confidence)
    segments = segment_model(model)
    _, hip_id, _, ankle_id, _, _ = SIDE_IDS[trial.side]
    scale, unit = (calibration.scale * 100, 'cm') if calibration else (1., 'px')
    if baseline and (baseline['side'], baseline['facing']) != (trial.side, trial.facing):
        raise ValueError('立位基準と動画の身体側・向きは一致させてください。')
    reference_angle = baseline['trunk_angle_deg'] if baseline else None
    trajectory = []
    for pose in poses:
        points, _ = projected_landmarks(pose, confidence)
        estimate = estimate_body(points, segments, min_length_px=max(1., pose.height * .001))
        hx, hy = estimate.hip or (None, None)
        cx, cy = estimate.com or (None, None)
        signal = ((1 if trial.facing == 'right' else -1) * (points[ankle_id][0] - points[hip_id][0]) / pose.height
                  if ankle_id in points and hip_id in points else None)
        features = analyze_sample(pose, settings)['metrics']
        trunk = features['trunk_angle_deg']
        trajectory.append(dict(frame_id=pose.frame_id, timestamp_ms=pose.timestamp_s * 1000,
                               image_width=pose.width, image_height=pose.height,
                               hip_midpoint_x=hx, hip_midpoint_y=hy, estimated_com_x=cx, estimated_com_y=cy,
                               estimated_com_height=None if cy is None else -cy * scale,
                               height_unit=unit, normalized_com_height=None if cy is None else -cy / pose.height,
                               hip_midpoint_height=None if hy is None else -hy * scale,
                               valid=cy is not None, quality_flag=('inference_error' if pose.error else
                                                                  'missing_segments' if estimate.missing else 'ok'),
                               usable_segments=list(estimate.segments), missing_segments=estimate.missing,
                               gait_signal=signal, trunk_angle_deg=trunk,
                               baseline_trunk_delta_deg=trunk - reference_angle if trunk is not None and reference_angle is not None else None,
                               hip_relative_position=features['hip_relative_position']))
    for field, filtered in (('estimated_com_height', 'filtered_com_height'), ('hip_midpoint_height', 'filtered_hip_height')):
        for row, value in zip(trajectory, filter_heights([r[field] for r in trajectory], times, filters)):
            row[filtered] = value
    candidates = candidate_frames([r['gait_signal'] for r in trajectory], times, ids)
    return TrialAnalysis(trial, poses, trajectory, candidates, calibration, model, confidence, filters, mass_kg, baseline)


def trial_cycles(result: TrialAnalysis, boundaries: tuple[int, ...]) -> list[dict]:
    rows = result.trajectory
    times = [r['timestamp_ms'] / 1000 for r in rows]
    cycles = cycles_from_boundaries(boundaries, times, [r['frame_id'] for r in rows])
    gap_limit = max_frame_gap(times)
    output = []
    for i, cycle in enumerate(cycles, 1):
        a, b = cycle.start, cycle.end
        run = rows[a:b + 1]
        timing = cycle.timing_valid and all(y - x <= gap_limit for x, y in zip(times[a:b], times[a + 1:b + 1]))
        top, bottom, delta = height_range([r['filtered_com_height'] for r in run]) if timing else (None,) * 3
        _, _, hip_delta = height_range([r['filtered_hip_height'] for r in run]) if timing else (None,) * 3
        energy, joules = potential_energy(delta / 100 if result.calibration and delta is not None else None,
                                          result.mass_kg)
        output.append(dict(cycle_id=i, condition=result.trial.condition, cycle_start_ms=rows[a]['timestamp_ms'],
                           cycle_end_ms=rows[b]['timestamp_ms'], start_frame_id=rows[a]['frame_id'],
                           end_frame_id=rows[b]['frame_id'], cycle_duration_s=cycle.duration_s,
                           com_max_height=top, com_min_height=bottom, vertical_oscillation=delta,
                           hip_vertical_oscillation=hip_delta, vertical_oscillation_unit=rows[a]['height_unit'],
                           potential_energy_change_j_per_kg=energy, potential_energy_change_j=joules,
                           valid=delta is not None, timing_valid=timing,
                           quality_flag='invalid_timing' if not timing else 'missing_com' if delta is None else 'ok'))
    return output


def trial_summary(result: TrialAnalysis, cycles: list[dict]) -> dict:
    rows = result.trajectory

    def vals(records, key):
        return [r[key] for r in records if r[key] is not None]

    def mean(records, key):
        data = vals(records, key)
        return fmean(data) if data else None

    oscillations = vals(cycles, 'vertical_oscillation')
    durations = [c['cycle_duration_s'] for c in cycles if c['timing_valid']]
    count = sum(r['valid'] for r in rows)
    return asdict(result.trial) | dict(condition_instruction=CONDITIONS[result.trial.condition],
        com_vertical_oscillation_mean=fmean(oscillations) if oscillations else None,
        com_vertical_oscillation_median=median(oscillations) if oscillations else None,
        com_vertical_oscillation_std=pstdev(oscillations) if len(oscillations) >= 2 else None,
        hip_vertical_oscillation_mean=mean(cycles, 'hip_vertical_oscillation'),
        potential_energy_change_j_per_kg=mean(cycles, 'potential_energy_change_j_per_kg'),
        potential_energy_change_j=mean(cycles, 'potential_energy_change_j'),
        trunk_angle_mean_deg=mean(rows, 'trunk_angle_deg'), baseline_trunk_delta_mean_deg=mean(rows, 'baseline_trunk_delta_deg'),
        hip_relative_position_mean=mean(rows, 'hip_relative_position'),
        cadence_spm=120 / fmean(durations) if durations else None,
        mean_cycle_duration_s=fmean(durations) if durations else None,
        estimated_steps_in_valid_timing_cycles=2 * len(durations), valid_frame_ratio=count / len(rows),
        missing_frame_count=len(rows) - count, frame_count=len(rows), candidate_cycle_count=len(cycles),
        valid_cycle_count=len(oscillations), height_unit=rows[0]['height_unit'])
