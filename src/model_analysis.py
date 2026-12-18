"""Side-view, frame-aligned model comparison; no anatomical pelvic tilt inference."""
from __future__ import annotations

from contextlib import ExitStack, closing
from dataclasses import asdict, dataclass
import math
from statistics import fmean

from form_analyzer import joint_angle
from .anthropometric_model import segment_model
from .center_of_mass import estimate_body
from .model_engines import MP, RT, COMMON, MediaPipeEngine, RTMPoseEngine, digest
from .video_processor import MAX_DECODED_FRAMES, select_frames, replay_frames

METRICS = ('trunk_deg', 'hip_deg', 'knee_deg', 'hip_ankle_ratio', 'hip_delta_pct',
           'trunk_delta_deg', 'hip_mid_height_px', 'hip_rise_px', 'inference_time_ms')


def _playback_indices(timeline, fps, end):
    """Nearest source sample per CFR tick, relative to the first selected PTS."""
    first = timeline[0][1]
    # Do not extend a short decode to fill an arbitrarily long requested interval.
    duration = min(end, timeline[-1][1] + 1 / fps) - first
    count = max(1, round(duration * fps))
    if count > MAX_DECODED_FRAMES:
        raise ValueError('MP4 の出力フレーム数が上限を超えます。区間を短くしてください。')
    indices = []
    i = 0
    for tick in range(count):
        t = first + tick / fps
        while i + 1 < len(timeline) and t > (timeline[i][1] + timeline[i+1][1]) / 2:
            i += 1
        indices.append(i)
    return indices


def clip_plan(path, interval, *, require_constant_rate=False):
    info, targets, warnings = select_frames(path, {'run': interval}, require_constant_rate=require_constant_rate)
    timeline = targets['run']
    drift = any(abs((t - timeline[0][1]) * info.fps - i) > .1 for i, (_, t) in enumerate(timeline))
    if require_constant_rate and drift:
        raise ValueError('時刻が公称 FPS と一致しません。固定 FPS (CFR) に変換してください。')
    plan = dict(video_sha256=digest(path), **asdict(info), interval=interval, warnings=warnings,
                frames=timeline, time_basis='nominal FPS' if any('fallback' in w for w in warnings) else 'relative PTS')
    if drift or any(w.startswith('Variable frame rate') for w in warnings):
        indices = _playback_indices(timeline, info.fps, interval[1])
        plan.update(playback_indices=indices, playback_method='nearest PTS at nominal FPS from first selected frame')
        used = len(set(indices))
        warnings.append(f'動画の時刻と公称 FPS に差があります。推論・CSV は元の {len(timeline)} フレームと時刻を保持します。'
                        f'MP4 のみ {info.fps:.3f} fps に合わせ、各時刻に最も近い画像とその測定値を表示します'
                        f'（重複 {len(indices)-used}、省略 {len(timeline)-used}）。')
    return plan


def _angle(a, b, c, minimum):
    if a is None or b is None or c is None or min(math.dist(a, b), math.dist(b, c)) < minimum:
        return None
    angle = joint_angle(a, b, c)
    return angle if math.isfinite(angle) else None


def metrics(pose, side, facing, body_model=None, baseline=None):
    if side not in ('left', 'right') or facing not in ('left', 'right'):
        raise ValueError('Specify side and facing')
    sign = 1 if facing == 'right' else -1
    shoulder, hip, knee, ankle = (pose.point(f'{side}_{j}') for j in ('shoulder', 'hip', 'knee', 'ankle'))
    minimum = max(1., .001 * pose.image_width)
    trunk = ratio = midpoint = com = None
    if shoulder and hip and hip[1] - shoulder[1] >= minimum:
        trunk = math.degrees(math.atan2(sign * (shoulder[0] - hip[0]), hip[1] - shoulder[1]))
    if hip and knee and ankle:
        thigh, shin = math.dist(hip, knee), math.dist(knee, ankle)
        if min(thigh, shin) >= minimum:
            ratio = sign * (hip[0] - ankle[0]) / (thigh + shin)
    left, right = pose.point('left_hip'), pose.point('right_hip')
    if left and right:
        midpoint = tuple((a + b) / 2 for a, b in zip(left, right))
    if pose.model_name == MP and body_model:
        points = {r['landmark_id']: (r['x_px'], r['y_px']) for r in pose.raw if r['valid']}
        com = estimate_body(points, segment_model(body_model), min_length_px=minimum).com
    delta = trunk_delta = None
    if baseline:
        if baseline['model_name'] != pose.model_name or baseline['model_version'] != pose.model_version:
            raise ValueError('基準とのモデル不一致')
        if ratio is not None and baseline['hip_ankle_ratio'] is not None:
            delta = 100 * (ratio - baseline['hip_ankle_ratio'])
        if trunk is not None and baseline['trunk_deg'] is not None:
            trunk_delta = trunk - baseline['trunk_deg']
    return dict(model_name=pose.model_name, model_version=pose.model_version, frame_id=pose.frame_id,
                timestamp_ms=pose.timestamp_ms, inference_time_ms=pose.inference_time_ms,
                valid=pose.valid, error=pose.error, valid_common=sum(pose.point(k) is not None for k in COMMON),
                trunk_deg=trunk, hip_deg=_angle(shoulder, hip, knee, minimum),
                knee_deg=_angle(hip, knee, ankle, minimum), hip_ankle_ratio=ratio,
                hip_delta_pct=delta, trunk_delta_deg=trunk_delta,
                hip_mid_x_px=midpoint[0] if midpoint else None, hip_mid_y_px=midpoint[1] if midpoint else None,
                hip_mid_height_px=pose.image_height - midpoint[1] if midpoint else None,
                com_x_px=com[0] if com else None, com_y_px=com[1] if com else None)


@dataclass
class Trial2D:
    plan: dict
    settings: dict
    models: dict
    poses: dict
    rows: dict
    references: dict


def analyze(path, plan, settings, names, reference=None, progress=None):
    poses, rows, references = ({n: [] for n in names}, {n: [] for n in names}, {})
    geometry = (settings['side'], settings['facing'], settings.get('body_model'))
    with ExitStack() as stack:
        engines = {}
        for n in names:
            args = settings['threshold'], settings['mirrored']
            if n == MP:
                engine = MediaPipeEngine(*args)
            elif n == RT:
                engine = RTMPoseEngine(*args, settings['mode'], settings['device'])
            else:
                raise ValueError(n)
            engines[n] = stack.enter_context(closing(engine))
            if reference is not None:
                ref = engine.estimate_image(reference)
                references[n] = metrics(ref, *geometry) | {'raw': ref.raw}
        stamps = dict(plan['frames'])
        for i, (fid, image) in enumerate(replay_frames(path, stamps)):
            if image.shape[:2] != (plan['height'], plan['width']):
                raise ValueError('動画の解像度が一致しません。')
            for n, engine in engines.items():
                result = engine.estimate_frame(image, fid, stamps[fid] * 1000)
                poses[n].append(result)
                rows[n].append(metrics(result, *geometry, references.get(n)))
            if progress:
                progress((i + 1) / len(stamps))
        models = {n: e.get_model_info() for n, e in engines.items()}
    for values in rows.values():
        origin = next((r['hip_mid_height_px'] for r in values if r['hip_mid_height_px'] is not None), None)
        for r in values:
            y = r['hip_mid_height_px']
            r['hip_rise_px'] = y - origin if y is not None else None
    return Trial2D(plan, settings, models, poses, rows, references)


def mean(values):
    clean = [v for v in values if v is not None]
    return fmean(clean) if clean else None


def summary(trial):
    for name, rows in trial.rows.items():
        heights = [r['hip_mid_height_px'] for r in rows if r['hip_mid_height_px'] is not None]
        yield dict(model=name, frames=len(rows), missing_frames=sum(not r['valid'] for r in rows),
                   missing_rate=mean(not r['valid'] for r in rows),
                   missing_joint_rate=1 - mean(r['valid_common'] for r in rows) / len(COMMON),
                   hip_mid_range_px=max(heights) - min(heights) if len(heights) >= 2 else None,
                   **{k: mean(r[k] for r in rows) for k in METRICS},
                   **{f'n_{k}': sum(r[k] is not None for r in rows) for k in METRICS})


def condition_summary(trials):
    """Independent-trial contrasts, never subtract two engines or match gait events by time."""
    results = [dict(condition=c, **s) for c, t in trials.items() for s in summary(t)]
    neutral = {s['model']: s for s in results if s['condition'] == 'N'}
    if set(trials) == set('NAP'):
        for row in results:
            base = neutral[row['model']]
            for metric in ('trunk_deg', 'hip_deg', 'knee_deg', 'hip_mid_range_px', 'hip_ankle_ratio'):
                ratio = metric == 'hip_ankle_ratio'
                key = 'hip_shift_vs_N_pct' if ratio else metric + '_vs_N'
                row[key] = (None if None in (base[metric], row[metric]) else
                            (row[metric] - base[metric]) * (100 if ratio else 1))
    return results


def paired_summary(trial):
    """Use only pairs where this metric is available on both models."""
    if set(trial.rows) != {MP, RT}:
        return []
    results = []
    for metric in ('trunk_deg', 'hip_deg', 'knee_deg', 'hip_ankle_ratio', 'hip_mid_height_px'):
        pairs = []
        for a, b in zip(trial.rows[MP], trial.rows[RT], strict=True):
            if (a['frame_id'], a['timestamp_ms']) != (b['frame_id'], b['timestamp_ms']):
                raise ValueError('Frame alignment failed')
            if None not in (a[metric], b[metric]):
                pairs.append((a[metric], b[metric]))
        results.append(dict(metric=metric, paired_frames=len(pairs),
                            mean_mediapipe=mean(a for a, _ in pairs), mean_rtmpose=mean(b for _, b in pairs),
                            mean_absolute_difference=mean(abs(a-b) for a, b in pairs)))
    return results


def coordinates(trial, index):
    poses = {n: p[index] for n, p in trial.poses.items()}
    fid, stamp = trial.plan['frames'][index]
    if any((p.frame_id, p.timestamp_ms) != (fid, stamp * 1000) for p in poses.values()):
        raise ValueError('Frame alignment failed')
    for joint in COMMON:
        row = dict(frame_id=fid, timestamp_ms=stamp * 1000, joint=joint)
        pts = []
        for n, p in poses.items():
            pt = p.point(joint)
            row[n + '_x_px'], row[n + '_y_px'] = pt or (None, None)
            row[n + '_score'] = p.confidence[joint]
            if pt:
                pts.append(pt)
        row['disagreement_px'] = math.dist(*pts) if len(pts) == 2 else None
        yield row


def evaluate(trial, labels):
    details, averages = [], []
    for name, sequence in trial.poses.items():
        rows = []
        for (index, joint), xy in labels.items():
            p = sequence[index]
            if joint not in COMMON or not (0 <= xy[0] < p.image_width and 0 <= xy[1] < p.image_height):
                raise ValueError('Invalid reference point')
            point = p.point(joint)
            err = math.dist(xy, point) if point else None
            rows.append(dict(model=name, frame_id=p.frame_id, timestamp_ms=p.timestamp_ms, joint=joint,
                             reference_x=xy[0], reference_y=xy[1], pixel_error=err,
                             normalized_error=err / math.hypot(p.image_width, p.image_height) if point else None,
                             inference_time_ms=p.inference_time_ms))
        if rows:
            averages.append(dict(model=name, labels=len(rows), mean_error_px=mean(r['pixel_error'] for r in rows),
                                 mean_normalized_error=mean(r['normalized_error'] for r in rows),
                                 missing_detection_rate=mean(r['pixel_error'] is None for r in rows)))
        details.extend(rows)
    return details, averages
