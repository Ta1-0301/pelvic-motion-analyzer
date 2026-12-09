"""Descriptive contrasts; incompatible trials are never silently pooled."""
import math

from .com_analysis import CONDITIONS

METRICS = {
    'com_vertical_oscillation_mean': ('推定重心上下動・平均', 'height'),
    'com_vertical_oscillation_median': ('推定重心上下動・中央値', 'height'),
    'com_vertical_oscillation_std': ('推定重心上下動・標準偏差', 'height'),
    'hip_vertical_oscillation_mean': ('Hip Midpoint 上下動・平均', 'height'),
    'potential_energy_change_j_per_kg': ('位置エネルギー変化幅・平均', 'J/kg'),
    'potential_energy_change_j': ('位置エネルギー変化幅・平均', 'J'),
    'trunk_angle_mean_deg': ('体幹前傾角・平均', 'deg'),
    'baseline_trunk_delta_mean_deg': ('立位基準からの体幹角度差・平均', 'deg'),
    'hip_relative_position_mean': ('腰の相対位置・平均', 'leg_length_ratio'),
    'cadence_spm': ('推定ピッチ', 'steps/min'),
    'valid_frame_ratio': ('COM有効フレーム率', 'ratio'),
}


def compare_trials(summaries: dict, *, matched_setup: bool, same_dimensions: bool,
                   duplicate_measurement: bool = False) -> tuple[list[dict], list[str]]:
    rows, warnings = [], []
    if set(summaries) != set(CONDITIONS):
        return rows, ['N・A・Pの全3条件を解析すると記述的比較を表示します。']
    n, a, p = (summaries[c] for c in CONDITIONS)
    if not matched_setup:
        warnings.append('カメラ位置・照明などの統一が確認されていないため、条件差は算出しません。')
    for key, label in (('treadmill_speed_kmh', '速度'), ('incline_percent', '傾斜'), ('footwear', 'シューズ'),
                       ('camera_view', 'カメラ方向'), ('side', '身体側'), ('facing', '身体の向き'), ('source', 'データ種別')):
        if n[key] != a[key] or n[key] != p[key] or (key == 'footwear' and not n[key].strip()):
            warnings.append(f'{label}が統一されていないか未記入です。条件差は算出しません。')
    if len({entry['trial_order'] for entry in (n, a, p)}) != 3:
        warnings.append('試行順が重複しています。条件差は算出しません。')
    if duplicate_measurement:
        warnings.append('実測条件に同一の動画ファイルが使われています。条件差は算出しません。')
    spans = [t['analysis_end_seconds'] - t['analysis_start_seconds'] for t in (n, a, p)]
    if max(spans) - min(spans) > .05:
        warnings.append('解析区間の長さが異なります。解釈に注意してください。')
    common = not any('条件差は算出しません' in w for w in warnings)
    height_units = [t['height_unit'] for t in (n, a, p)]
    same_units = len(set(height_units)) == 1
    spatial_ok = same_units and (height_units[0] == 'cm' or same_dimensions)
    if not spatial_ok:
        warnings.append('校正状態または画素解像度が揃わないため、上下動の条件差は算出しません。')
    for name, (_, unit) in METRICS.items():
        values = [t.get(name) for t in (n, a, p)]
        allowed = common and (unit != 'height' or spatial_ok) and (unit not in ('J/kg', 'J') or height_units == ['cm'] * 3)

        def diff(x, y):
            return x - y if allowed and x is not None and y is not None and math.isfinite(x) and math.isfinite(y) else None

        x, y, z = values
        rows.append(dict(metric_name=name, N_value=x, A_value=y, P_value=z, A_minus_N=diff(y, x),
                         P_minus_N=diff(z, x), A_minus_P=diff(y, z),
                         unit=(height_units[0] if same_units else 'mixed') if unit == 'height' else unit,
                         N_unit=height_units[0] if unit == 'height' else unit,
                         A_unit=height_units[1] if unit == 'height' else unit,
                         P_unit=height_units[2] if unit == 'height' else unit))
    return rows, warnings
