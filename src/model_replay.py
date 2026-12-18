"""Re-render local 2D runs from exported pixels and measurements, without inference."""
from __future__ import annotations

import csv
from dataclasses import asdict
import math
from pathlib import Path

from .data_export import _is_link, load_session
from .model_analysis import Trial2D
from .model_engines import MAP, MP, RT, PIXELS, SCHEMAS, PoseResult, digest
from .model_export import output
from .model_video import FOLDERS, encode, nap_2d, render_2d
from .reference_store import _published


def runs(root, sid, names, conditions):
    load_session(root, sid)
    for folder, meta in _published(Path(root) / sid, 'models2d-', 'metadata.json'):
        if (meta.get('schema') == 'models2d/1' and meta.get('session_id') == sid
                and set(meta['trials']) == set(conditions)
                and all(set(t['models']) == set(names) for t in meta['trials'].values())):
            yield folder, meta


def _read(folder, name):
    path = folder / name
    if _is_link(folder.parent) or _is_link(folder) or _is_link(path):
        raise ValueError('Linked analysis files are not supported')
    with path.open(encoding='utf-8-sig', newline='') as file:
        yield from csv.DictReader(file)


def _trial(folder, info, path):
    plan = info['plan']
    if digest(path) != plan['video_sha256']:
        raise ValueError('解析時と同じ元ファイルを選択してください。')
    poses, rows = {}, {}
    for name in info['models']:
        src = folder / FOLDERS[name]
        poses[name], rows[name] = [], []
        landmarks = iter(_read(src, 'landmarks.csv'))
        point = next(landmarks, None)
        for (fid, t), row in zip(plan['frames'], _read(src, 'metrics.csv'), strict=True):
            if (int(row['frame_id']), float(row['timestamp_ms']), row['model_name']) != (fid, t*1000, name):
                raise ValueError('Metrics alignment failed')
            pixels = {}
            while point and int(point['frame_id']) == fid:
                index = int(point['landmark_id'])
                if float(point['timestamp_ms']) != t*1000 or index in pixels:
                    raise ValueError('Landmark alignment failed')
                pixels[index] = ((float(point['x_px']), float(point['y_px']))
                                 if point['valid'] == 'True' else (math.nan, math.nan))
                point = next(landmarks, None)
            if pixels and set(pixels) != set(range(33 if name == MP else 26)):
                raise ValueError('Landmark schema mismatch')
            if not pixels and row['valid'] == 'True':
                raise ValueError('Missing landmark rows')
            keys = {k: pixels.get(i, (math.nan, math.nan)) for k, i in MAP[name].items()}
            poses[name].append(PoseResult(fid, t*1000, name, row['model_version'], SCHEMAS[name], keys, {},
                row['valid'] == 'True', PIXELS, plan['width'], plan['height'], float(row['inference_time_ms']),
                [], row['error'] or None))
            values = {k: float(row[k]) if row[k] else None for k in ('hip_mid_x_px','hip_mid_y_px',
                      'hip_rise_px','hip_ankle_ratio','trunk_deg','hip_deg','knee_deg')}
            rows[name].append(dict(frame_id=fid, timestamp_ms=t*1000, **values))
        if point:
            raise ValueError('Unexpected landmark rows')
    return Trial2D(plan, info['settings'], info['models'], poses, rows, info['references'])


def rerender(root, sid, run, paths, names, display):
    if not set(names) <= {MP, RT} or not set(paths) <= set('NAP'):
        raise ValueError('Unknown model or condition')
    saved = next(((p, m) for p, m in runs(root, sid, names, paths) if p.name == run), None)
    if not saved:
        raise ValueError('同じセッション・条件・モデルの保存結果がありません。')
    source, meta = saved
    trials = {c: _trial(source / c, meta['trials'][c], p) for c, p in paths.items()}
    settings = dict(source_run=run, trials=meta['trials'], display=asdict(display))
    movies = []
    with output(root, sid, 'replay2d', settings) as (folder, dest):
        for c, t in trials.items():
            for kind in [*names, *(['comparison'] if len(names) == 2 else [])]:
                filename = f'{c}_{FOLDERS.get(kind, kind)}.mp4'
                encode(folder / filename, t.plan['fps'], render_2d(paths[c], t, display, c, kind))
                movies.append(dest / filename)
        if len(trials) == 3:
            for name in names:
                filename = f'nap_{FOLDERS[name]}.mp4'
                encode(folder / filename, trials['N'].plan['fps'], nap_2d(paths, trials, display, name))
                movies.append(dest / filename)
    return dest, movies
