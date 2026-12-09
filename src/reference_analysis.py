"""Side-view, foot-anchored 2D comparison. Separate from the legacy N/A/P protocol."""
from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import fmean, median, pstdev

from .posture_analysis import FramePose, _landmark

METHOD_VERSION = "reference-2d-v1"
SIDE_IDS = {"left": (11, 23, 25, 27, 29, 31), "right": (12, 24, 26, 28, 30, 32)}
METRIC_PAIRS = (
    ("hip_relative_position", "baseline_hip_position", "comparison_hip_position", "hip_displacement_percent", 100),
    ("trunk_angle_deg", "baseline_trunk_angle", "comparison_trunk_angle", "delta_trunk_angle", 1),
    ("pelvic_angle_deg", "baseline_pelvic_angle", "comparison_pelvic_angle", "delta_pelvic_angle", 1),
)
MAX_GAP_S = 0.5


@dataclass(frozen=True)
class ReferenceSettings:
    facing: str
    side: str
    confidence: float = 0.5
    full_body_confirmed: bool = False
    level_confirmed: bool = False
    comparable_setup_confirmed: bool = False
    jump_speed: float = 4.0  # Image widths per second.
    conditions: str = ""

    def __post_init__(self):
        if self.facing not in ("left", "right") or self.side not in SIDE_IDS:
            raise ValueError("撮影方向と見えている身体側を指定してください。")
        if not 0 <= self.confidence <= 1 or not math.isfinite(self.jump_speed) or self.jump_speed <= 0:
            raise ValueError("品質しきい値が範囲外です。")


WARNINGS = {
    "missing": "必要なランドマークが検出されていません。横から全身が写る素材を使用してください。",
    "low_confidence": "信頼度の低いランドマークを除外しました。照明や遮蔽を確認してください。",
    "out_of_frame": "身体の一部がフレーム外です。肩・腰・足首・足部が写る素材を使用してください。",
    "inference_error": "一部の姿勢推定に失敗しました。画像形式・モデルを確認してください。",
    "shoulder_or_hip_unusable": "肩または腰を計測できないフレームがあります。",
    "ankle_unusable": "足首が見切れているか検出が不十分なフレームがあります。",
    "leg_length_unavailable": "推定脚長を計算できず、腰の相対位置が欠損したフレームがあります。",
    "foot_unusable": "かかと・つま先から足部の基準点を得られないフレームがあります。",
    "trunk_unusable": "肩が腰より上にないか、体幹の線分が短すぎるフレームがあります。",
    "jump": "急なランドマークの座標変化を除外しました。",
    "bad_markers": "ASIS・PSIS の指定を確認してください。ASIS は指定した前方側で、2点は画像内かつ別の位置にしてください。",
    "blur": "画像が不鮮明な可能性があります。ピント・動きブレを目視で確認してください。",
}


def warning_text(flags):
    return [text for key, text in WARNINGS.items() if key in flags]


def setup_warnings(settings: ReferenceSettings, baseline_settings=None):
    messages = []
    if not settings.full_body_confirmed:
        messages.append("全身が真横から写っているか未確認です。遮蔽やカメラ角度による誤差に注意してください。")
    if not settings.level_confirmed:
        messages.append("カメラの水平が未確認です。画像の傾きは自動補正しません。")
    if baseline_settings is not None:
        if not settings.comparable_setup_confirmed:
            messages.append("基準と比較の撮影角度・カメラ高さ・距離の一致が未確認です。正規化で遠近差や斜め撮影は補正できません。")
        if settings.facing != baseline_settings['facing']:
            messages.append("基準と元画像の向きが異なります。符号を補正しましたが、左右反転の指定と解剖学的な側を目視確認してください。")
        if not baseline_settings.get('full_body_confirmed') or not baseline_settings.get('level_confirmed'):
            messages.append("基準写真の撮影条件に未確認項目があります。")
        if settings.confidence != baseline_settings['confidence']:
            messages.append("基準と比較のランドマーク信頼度しきい値が異なります。")
    return messages


def marker_angle(markers, width, height, facing):
    """Positive when ipsilateral ASIS is lower than PSIS; projected marker angle only."""
    if markers is None:
        return None
    (ax, ay), (px, py) = markers['asis'], markers['psis']
    if not all(math.isfinite(v) for v in (ax, ay, px, py)):
        return None
    if not (0 <= ax < width and 0 <= px < width and 0 <= ay < height and 0 <= py < height):
        return None
    dx = (1 if facing == 'right' else -1) * (ax - px)
    if dx < max(1, width * .001):
        return None
    return math.degrees(math.atan2(ay - py, dx))


def analyze_sample(pose: FramePose, settings: ReferenceSettings, *, markers=None,
                   captured_at=None, blur=None, blurry=False, previous=None) -> dict:
    """Return all raw landmarks and gated metrics; previous is optional for VIDEO only."""
    w, h = pose.width, pose.height
    ids = SIDE_IDS[settings.side]
    shoulder, hip, knee, ankle, heel, toe = ids
    direction = 1 if settings.facing == 'right' else -1
    available = pose.landmarks or []
    flags = set()
    rows, points, scores = [], {}, {}
    if pose.error:
        flags.add('inference_error')
    for index in range(33):
        values, score, issue = _landmark(available[index] if index < len(available) else None,
                                         w, h, settings.confidence)
        if pose.error:
            issue = 'inference_error'
        if index in ids:
            if issue is None and previous is not None:
                x, y = values['x_px'] / w, values['y_px'] / w
                if index in previous:
                    old_x, old_y, stamp = previous[index]
                    dt = pose.timestamp_s - stamp
                    if 0 < dt <= MAX_GAP_S and math.hypot(x - old_x, y - old_y) > settings.jump_speed * dt:
                        issue = 'jump'
                if issue is None:
                    previous[index] = (x, y, pose.timestamp_s)
            elif issue is not None and previous is not None:
                previous.pop(index, None)
            if issue:
                flags.add(issue)
            else:
                points[index], scores[index] = (values['x_px'], values['y_px']), score
        rows.append(dict(landmark_id=index, valid=issue is None, quality_flag=issue, **values))
    minimum = max(1., w * .001)
    leg, trunk, r, foot = None, None, None, (None, None)
    if all(i in points for i in (hip, knee, ankle)):
        upper, lower = math.dist(points[hip], points[knee]), math.dist(points[knee], points[ankle])
        if min(upper, lower) >= minimum:
            leg = upper + lower
    if leg is None:
        flags.add('leg_length_unavailable')
    if ankle not in points:
        flags.add('ankle_unusable')
    if heel in points and toe in points:
        foot = tuple((a + b) / 2 for a, b in zip(points[heel], points[toe]))
        if leg is not None:
            r = direction * (points[hip][0] - foot[0]) / leg
    else:
        flags.add('foot_unusable')
    if shoulder in points and hip in points:
        sx, sy = points[shoulder]
        hx, hy = points[hip]
        if hy - sy >= minimum:
            trunk = math.degrees(math.atan2(direction * (sx - hx), hy - sy))
        else:
            flags.add('trunk_unusable')
    else:
        flags.add('shoulder_or_hip_unusable')
    pelvis = marker_angle(markers, w, h, settings.facing)
    if markers is not None and pelvis is None:
        flags.add('bad_markers')
    if blurry:
        flags.add('blur')
    # Diagnostic 0..1, not a clinical probability; failures count as zero.
    quality = sum(scores.values()) / len(ids)
    measurement_quality = {
        'hip': min(scores[i] for i in (hip, knee, ankle, heel, toe)) if r is not None else None,
        'trunk': min(scores[i] for i in (hip, shoulder)) if trunk is not None else None,
    }
    return dict(width=w, height=h, facing=settings.facing, side=settings.side,
                frame_id=pose.frame_id, timestamp_s=pose.timestamp_s, captured_at=captured_at,
                blur_score=blur, quality_score=quality, measurement_quality=measurement_quality,
                quality_flags=sorted(flags), landmarks=rows, markers=markers if pelvis is not None else None,
                metrics=dict(hip_relative_position=r, trunk_angle_deg=trunk, leg_length_px=leg,
                             foot_x_px=foot[0], foot_y_px=foot[1], pelvic_angle_deg=pelvis))


def _stats(values):
    clean = [v for v in values if v is not None]
    if not clean:
        return dict(count=0, mean=None, min=None, max=None, stddev=None, median=None)
    return dict(count=len(clean), mean=fmean(clean), min=min(clean), max=max(clean),
                stddev=pstdev(clean), median=median(clean))


def aggregate_baseline(samples):
    if not samples:
        raise ValueError("基準画像を選択してください。")
    if len({(s['side'], s['facing']) for s in samples}) != 1:
        raise ValueError("基準画像の向きと解剖学的な側を統一してください。")
    if not any(s['metrics']['hip_relative_position'] is not None and s['metrics']['trunk_angle_deg'] is not None
               for s in samples):
        raise ValueError("基準姿勢を登録できません。腰の相対位置と体幹角度を同時に計測できる全身側面写真が必要です。")
    keys = ('hip_relative_position', 'trunk_angle_deg', 'pelvic_angle_deg')
    stats = {key: _stats([s['metrics'][key] for s in samples]) for key in keys}
    stats['quality_score'] = _stats([s['quality_score'] for s in samples])
    center = {key: item['median'] for key, item in stats.items()}
    # Closest joint-valid, observed photo to the median (the median is not necessarily a real photo).
    usable = [(i, s) for i, s in enumerate(samples) if all(s['metrics'][key] is not None for key in keys[:2])]
    representative = min(usable, key=lambda pair: sum(abs(pair[1]['metrics'][key] - center[key]) / scale
                                                       for key, scale in zip(keys, (.05, 5))))[0]
    return dict(**center, stats=stats, representative_index=representative, sample_count=len(samples),
                side=samples[0]['side'], facing=samples[0]['facing'])


def compare_sample(baseline, sample, *, posture=None, image_type='photo'):
    if not baseline or baseline.get('hip_relative_position') is None or baseline.get('trunk_angle_deg') is None:
        raise ValueError("有効な基準姿勢を登録・選択してください。")
    if baseline['side'] != sample['side']:
        raise ValueError("基準と同じ解剖学的な側を撮影してください。")
    row = dict(image_type=image_type, posture=posture, frame_id=sample['frame_id'], timestamp_s=sample['timestamp_s'],
               quality_score=min(baseline['quality_score'], sample['quality_score']),
               comparison_pose_quality_score=sample['quality_score'], quality_flags=sample['quality_flags'],
               comparison_leg_length_px=sample['metrics']['leg_length_px'],
               hip_detection_confidence=sample['measurement_quality']['hip'],
               trunk_detection_confidence=sample['measurement_quality']['trunk'])
    for metric, ref_key, comp_key, diff_key, factor in METRIC_PAIRS:
        reference, value = baseline.get(metric), sample['metrics'][metric]
        row[ref_key], row[comp_key] = reference, value
        row[diff_key] = factor * (value - reference) if value is not None and reference is not None else None
    return row


def compare_running(baseline, frames, settings):
    previous = {}
    rows, landmarks = [], []
    for frame in frames:
        sample = analyze_sample(frame, settings, previous=previous)
        rows.append(compare_sample(baseline, sample, image_type='running_video'))
        landmarks.extend(dict(frame_id=frame.frame_id, timestamp_s=frame.timestamp_s, **lm)
                         for lm in sample['landmarks'])
    if not rows:
        raise ValueError("解析する走行フレームがありません。")
    metrics = ('comparison_hip_position', 'hip_displacement_percent', 'comparison_trunk_angle', 'delta_trunk_angle', 'quality_score')
    stats = [dict(metric=key, total_frames=len(rows), image_type='running_video',
                  **_stats([row[key] for row in rows])) for key in metrics]
    return rows, landmarks, stats


def scale_warnings(reference_sample, comparison_samples):
    """Large relative size change is only a framing/foreshortening heuristic."""
    ref = reference_sample['metrics']['leg_length_px']
    scales = [s['metrics']['leg_length_px'] / s['width'] for s in comparison_samples
              if s['metrics']['leg_length_px'] is not None]
    if ref and scales:
        ratio = median(scales) / (ref / reference_sample['width'])
        if ratio < .7 or ratio > 1.4:
            return ["画像内の推定脚長の比が大きく異なります。撮影距離、画角、撮影角度や走行中の脚の投影短縮を確認してください。"]
    return []
