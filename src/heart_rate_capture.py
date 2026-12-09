"""Read the desktop recorder's real host acquisition timestamps, not AVI playback FPS."""
import csv
from datetime import datetime, timezone
from hashlib import sha256
from io import StringIO
import json
import math

from .heart_rate_sync import parse_start


def _num(value):
    try:
        n = float(value)
    except (TypeError, ValueError):
        return None
    return n if math.isfinite(n) else None


def read_capture(meta_bytes, csv_bytes, participant_id, *, is_rear=False):
    meta = json.loads(meta_bytes)
    if not isinstance(meta, dict) or meta.get('participant_id') != participant_id:
        raise ValueError('デスクトップ記録の匿名IDが選択中の被験者と一致しません。')
    mode = meta.get('view_mode')
    config = meta.get('configuration')
    if mode not in ('side', 'front') or not isinstance(config, dict) or config.get('timestamp_domain') != 'host_monotonic_acquisition_ms':
        raise ValueError('PCでライブ撮影した main.py の metadata.json を指定してください。')
    if is_rear and mode != 'front':
        raise ValueError('背面として扱えるのはデスクトップの front モードのみです。')
    anchor = meta.get('clock_anchor')
    if not isinstance(anchor, dict):
        raise ValueError('撮影時刻の対応情報がありません。')
    wall, host, first = map(_num, (anchor.get('unix_time_ns'), anchor.get('host_monotonic_ms'),
                                  meta.get('first_frame_source_timestamp_ms')))
    if None in (wall, host, first):
        raise ValueError('撮影時刻の対応情報が不完全です。')
    derived = datetime.fromtimestamp(wall/1e9 + (first-host)/1000, timezone.utc)
    start = parse_start(meta['video_recording_start_time']) if meta.get('video_recording_start_time') else derived
    if abs((derived-start).total_seconds()) > .01:
        raise ValueError('撮影時計の情報が一致しません。')
    reader = csv.DictReader(StringIO(csv_bytes.decode('utf-8-sig'), newline=''))
    required = {'participant_id', 'session_id', 'view_mode', 'timestamp_ms', 'sample_index'}
    if not required.issubset(reader.fieldnames or []):
        raise ValueError('main.py の metrics.csv を指定してください。')
    rows = []
    for i, row in enumerate(reader):
        if i >= 108_000:
            raise ValueError('デスクトップ記録の行数上限を超えました。')
        if (row['participant_id'], row['session_id'], row['view_mode']) != (participant_id, meta.get('session_id'), mode):
            raise ValueError('metrics.csv と metadata.json は同じ撮影記録を指定してください。')
        stamp = _num(row['timestamp_ms'])
        if (_num(row['sample_index']) != i or stamp is None or stamp < 0 or
                (rows and stamp < rows[-1]['video_timestamp_ms'])):
            raise ValueError('デスクトップ記録のフレーム番号または時刻が不正です。')
        rows.append(dict(frame_id=i, video_timestamp_ms=stamp, pose_quality=None, hip_relative_position=None,
                         hip_displacement_percent=None, trunk_angle_deg=_num(row.get('trunk_lean_deg')) if mode == 'side' else None,
                         pelvic_obliquity_deg=_num(row.get('pelvic_obliquity_abs_deg')) if mode == 'front' else None))
    if not rows or rows[0]['video_timestamp_ms'] != 0:
        raise ValueError('最初の記録フレームがありません。')
    description = dict(video_id='desktop-' + sha256(meta_bytes + csv_bytes).hexdigest(),
                       view='rear' if is_rear else mode, video_start_basis='PC camera: first logged frame; read completion',
                       source_desktop_session_id=meta['session_id'], video_timestamp_basis='host read-completion; not playback FPS',
                       warnings=['AVIの公称FPSは取得時刻と一致しないため、この経路は動画プレーヤーと連動しません。'])
    return description, rows, start.isoformat()
