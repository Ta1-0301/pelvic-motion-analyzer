"""Participant-relative 2D marker decisions, abstention and holdout statistics."""
from __future__ import annotations

from collections import Counter
import math
from statistics import median

from .reference_analysis import compare_sample, marker_angle

LABELS = ('N', 'A', 'P')
METHOD = 'nap-marker-2d-v1'
MIN_PER_CLASS = 2
POSE_ONLY = 'pose_only'
MARKER = 'marker'


def marker_measurement(sample, placement):
    """Gate a projected angle; radius is an operator estimate in oriented-image pixels."""
    flags = set(sample['quality_flags'])
    if sample['metrics']['trunk_angle_deg'] is None or sample['metrics']['hip_relative_position'] is None:
        return None, None, '肩・腰・脚・足部の姿勢検出が不十分です。'
    if 'blur' in flags or 'inference_error' in flags:
        return None, None, '画像の鮮明さまたは姿勢推定の品質が不十分です。'
    if not placement or not placement.get('confirmed') or not placement.get('markers'):
        return None, None, '同側の ASIS・PSIS の実物マーカーが両方確認されていません。'
    radius = placement.get('radius_px')
    if radius is None or not math.isfinite(radius) or radius <= 0:
        return None, None, 'マーカー1点あたりの位置指定誤差（px）が未設定です。'
    marks = placement['markers']
    angle = marker_angle(marks, sample['width'], sample['height'], sample['facing'])
    (ax, ay), (px, py) = marks['asis'], marks['psis']
    if angle is None or abs(ax - px) <= 2 * radius:
        return None, None, 'マーカーの順序・間隔、または推定位置指定誤差を確認してください。'
    uncertainty = math.degrees(math.asin(2 * radius / math.hypot(ax - px, ay - py)))
    return angle, uncertainty, None


def baseline_reference(samples):
    measures = [marker_measurement(row['sample'], row['placement']) for row in samples]
    usable = [(i, a, u) for i, (a, u, _) in enumerate(measures) if a is not None]
    if not usable:
        return dict(angle=None, radius_deg=None, valid_count=0, representative_index=None, span_deg=None)
    center = median(a for _, a, _ in usable)
    # Cover observed baseline-to-baseline variation as well as click uncertainty.
    return dict(angle=center, radius_deg=max(abs(a - center) + u for _, a, u in usable), valid_count=len(usable),
                representative_index=min(usable, key=lambda row: abs(row[1] - center))[0],
                span_deg=max(a for _, a, _ in usable) - min(a for _, a, _ in usable))


def fit_calibration(baseline, samples):
    """Fit signed cutoffs from empirical supports, refusing invalid ordering or thin data."""
    if baseline['angle'] is None:
        raise ValueError('有効なマーカー付き基準写真が必要です。')
    intervals = {tag: [] for tag in LABELS}
    for row in samples:
        angle, radius, _ = marker_measurement(row['sample'], row['placement'])
        if angle is not None:
            delta = angle - baseline['angle']
            error = radius + baseline['radius_deg']
            intervals[row['label']].append((delta, delta - error, delta + error))
    if any(len(values) < MIN_PER_CLASS for values in intervals.values()):
        counts = ' / '.join(f'{tag}={len(values)}' for tag, values in intervals.items())
        raise ValueError(f'校正には N・A・P 各{MIN_PER_CLASS}枚以上の有効な別画像が必要です（{counts}）。')
    bands = {tag: dict(n=len(values), median=median(r[0] for r in values),
                       low=min(r[1] for r in values), high=max(r[2] for r in values),
                       observed_min=min(r[0] for r in values), observed_max=max(r[0] for r in values))
             for tag, values in intervals.items()}
    n, a, p = (bands[tag] for tag in LABELS)
    if not p['median'] < n['median'] < a['median'] or not p['median'] < 0 < a['median'] or not n['low'] <= 0 <= n['high']:
        raise ValueError('校正の P→N→A の順序・符号、または基準角と N 範囲の整合が得られません。ラベルと撮影を確認してください。')
    cut_a = max(n['high'], (n['high'] + a['low']) / 2, p['high'])
    cut_p = min(n['low'], (n['low'] + p['high']) / 2, a['low'])
    overlaps = [f'{first}/{second}' for first, second in (('N', 'A'), ('N', 'P'), ('A', 'P'))
                if max(bands[first]['low'], bands[second]['low']) <= min(bands[first]['high'], bands[second]['high'])]
    return dict(method=METHOD, bands=bands, threshold_A=cut_a, threshold_P=-cut_p, overlaps=overlaps)


def classify(delta, error, calibration):
    if calibration is None:
        return None, 'N・A・P の被験者別校正がありません。'
    lo, hi = delta - error, delta + error
    bands = calibration['bands']
    n = bands['N']
    candidates = [tag for tag, band in bands.items() if lo <= band['high'] and hi >= band['low']]
    if len(candidates) > 1:
        return None, '角度の誤差範囲が複数クラスの校正範囲と重複しています。'
    if lo > calibration['threshold_A']:
        return 'A', '角度差の誤差範囲全体が前傾側の校正境界を超えました。'
    if hi < -calibration['threshold_P']:
        return 'P', '角度差の誤差範囲全体が後傾側の校正境界を超えました。'
    if n['low'] <= lo <= hi <= n['high']:
        return 'N', '角度差の誤差範囲全体が N の校正範囲内です。'
    return None, '誤差範囲が分類境界に接するか、安定した N 範囲に収まりません。'


def compare(baseline, sample, placement, calibration, *, mode, comparable, trunk_tolerance, hip_tolerance):
    ref = baseline['reference']
    raw = compare_sample(baseline['aggregate'], sample)
    angle, delta, error, predicted = None, None, None, None
    status = 'abstain'
    quality = 'insufficient'
    if mode == MARKER:
        if not comparable:
            reason = 'カメラの水平・側面・高さ・距離の一致が未確認です。'
        else:
            angle, radius, reason = marker_measurement(sample, placement)
            if reason is None and ref['angle'] is None:
                reason = '基準写真で有効なマーカー角がありません。'
            elif reason is None:
                delta = angle - ref['angle']
                error = radius + ref['radius_deg']
                predicted, reason = classify(delta, error, calibration)
                status = 'classified' if predicted else 'abstain'
                quality = 'usable'
    elif mode == POSE_ONLY:
        trunk, hip = raw['delta_trunk_angle'], raw['hip_displacement_percent']
        if not comparable or trunk is None or hip is None or {'blur', 'inference_error'}.intersection(sample['quality_flags']):
            reason = '比較可能な撮影条件、または姿勢推定の品質が不足しています。'
        else:
            changes = []
            if abs(trunk) > trunk_tolerance:
                changes.append('体幹が前傾方向に変化' if trunk > 0 else '体幹が後傾方向に変化')
            if abs(hip) > hip_tolerance:
                changes.append('腰が前方に移動' if hip > 0 else '腰が後方に移動')
            reason = '・'.join(changes) if changes else '変化が小さい（設定した表示許容幅内）'
            status, quality = 'pose_change_only', 'usable'
    else:
        raise ValueError('計測モードが不正です。')
    auxiliary_valid = comparable and not {'blur', 'inference_error'}.intersection(sample['quality_flags'])
    return dict(predicted_label=predicted, classification_status=status,
                baseline_pelvic_angle=ref['angle'] if mode == MARKER else None, comparison_pelvic_angle=angle,
                delta_pelvic_angle=delta, delta_uncertainty_deg=error,
                trunk_angle=raw['comparison_trunk_angle'] if auxiliary_valid else None,
                delta_trunk_angle=raw['delta_trunk_angle'] if auxiliary_valid else None,
                hip_relative_position=raw['comparison_hip_position'] if auxiliary_valid else None,
                hip_displacement_percent=raw['hip_displacement_percent'] if auxiliary_valid else None, measurement_quality=quality,
                pose_quality_score=raw['comparison_pose_quality_score'], quality_flags=sample['quality_flags'],
                threshold_A=calibration['threshold_A'] if calibration and mode == MARKER else None,
                threshold_P=calibration['threshold_P'] if calibration and mode == MARKER else None,
                reason=reason, mode=mode)


def validation_statistics(rows):
    """Abstentions count as misses for all-sample accuracy and class recall."""
    rows = [r for r in rows if r.get('ground_truth_label') in LABELS and r.get('mode') == MARKER]
    if not rows:
        return None
    matrix = {tag: Counter() for tag in LABELS}
    for row in rows:
        if row.get('predicted_label') in LABELS:
            matrix[row['ground_truth_label']][row['predicted_label']] += 1
    abstain = Counter(r['ground_truth_label'] for r in rows if r.get('predicted_label') not in LABELS)
    total, rejected = len(rows), sum(abstain.values())
    correct = sum(matrix[tag][tag] for tag in LABELS)

    def rate(a, b):
        return a / b if b else None

    classes = []
    for tag in LABELS:
        tp = matrix[tag][tag]
        support = sum(matrix[tag].values()) + abstain[tag]
        predicted = sum(matrix[truth][tag] for truth in LABELS)
        classes.append(dict(label=tag, support=support, correct=tp, incorrect_classified=support - tp - abstain[tag],
                            incorrect_including_abstain=support - tp, abstained=abstain[tag],
                            precision=rate(tp, predicted), recall=rate(tp, support),
                            f1_score=rate(2 * tp, support + predicted)))
    return dict(images=total, participants=len({r['participant_id'] for r in rows}),
                sessions=len({r['session_id'] for r in rows}), correct=correct, accuracy=correct / total,
                classified_accuracy=rate(correct, total - rejected), abstained=rejected, abstention_rate=rejected / total,
                classes=classes, matrix=[{'actual': tag, **{p: matrix[tag][p] for p in LABELS}} for tag in LABELS])


def video_rows(poses, baseline, settings, placements, calibration, truths=None):
    from .reference_analysis import analyze_sample

    previous = {}
    truths = truths or {}
    rows = []
    for pose in poses:
        placement = placements.get(pose.frame_id)
        sample = analyze_sample(pose, settings, previous=previous,
                                blurry=bool(placement and placement.get('blurry')))
        row = compare(baseline, sample, placement, calibration, mode=MARKER,
                      comparable=settings.comparable_setup_confirmed and settings.level_confirmed
                      and settings.full_body_confirmed, trunk_tolerance=0, hip_tolerance=0)
        if calibration is None and row['delta_pelvic_angle'] is not None:
            row['reason'] = '静止校正は走行に未適用です（角度差のみ）。'
        rows.append(dict(frame_id=pose.frame_id, timestamp_s=pose.timestamp_s,
                         ground_truth_label=truths.get(pose.frame_id) if calibration else None, **row))
    valid = [r['delta_pelvic_angle'] for r in rows if r['delta_pelvic_angle'] is not None]
    return rows, dict(total_frames=len(rows), annotated_frames=len(placements), valid_angles=len(valid),
                      valid_fraction=len(valid) / len(rows) if rows else None,
                      median_delta_deg=median(valid) if valid else None,
                      abstained=sum(r['predicted_label'] is None for r in rows),
                      static_rules_exploratory=True)
