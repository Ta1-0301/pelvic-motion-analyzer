"""Append-only, session-scoped exports. Never persist source uploads implicitly."""
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .data_export import csv_bytes, json_bytes, load_session
from .model_analysis import condition_summary, coordinates, evaluate, paired_summary
from .model_engines import MAP, PIXELS
from .model_video import FOLDERS, encode, nap_2d, render_2d
from .reference_store import _publish, _record_id


@contextmanager
def output(root, sid, kind, metadata):
    session = load_session(root, sid)
    if session['session_id'] != sid:
        raise ValueError('Invalid session')
    now = datetime.now(timezone.utc)
    dest = Path(root) / sid / _record_id(kind, now)
    with _publish(dest) as folder:
        (folder / 'metadata.json').write_bytes(json_bytes(dict(schema=kind + '/1', session_id=sid,
            participant_id=session['participant_id'], exported_at=now.isoformat(), opencv=cv2.__version__,
            numpy=np.__version__, **metadata)))
        yield folder, dest


def export_2d(root, sid, trials, labels, display, paths=None):
    info = {c: dict(plan=t.plan, models=t.models, settings=t.settings, references=t.references)
            for c, t in trials.items()}
    metadata = dict(trials=info, coordinates=PIXELS, mapping=MAP, display=asdict(display),
                    mirrored_input='raw inference xy on unmirrored image; *_px on input',
                    normalization='error / image diagonal; hip-ankle forward dx / projected leg length',
                    height='image height - Hip Midpoint y; rise vs first valid; no smoothing',
                    com='optional MediaPipe de Leva Table 4; unavailable for HALPE26', video=bool(paths))
    movies = []
    with output(root, sid, 'models2d', metadata) as (folder, dest):
        for c, t in trials.items():
            directory = folder / c
            directory.mkdir()
            if len(t.models) == 2:
                (directory / 'paired.csv').write_bytes(csv_bytes(paired_summary(t)))
            for model, rows in t.rows.items():
                target = directory / FOLDERS[model]
                target.mkdir()
                (target / 'metrics.csv').write_bytes(csv_bytes(rows))
                raw = (dict(frame_id=p.frame_id, timestamp_ms=p.timestamp_ms, **r)
                       for p in t.poses[model] for r in p.raw)
                columns = None if any(p.raw for p in t.poses[model]) else [
                    'frame_id','timestamp_ms','landmark_id','x','y','x_px','y_px','confidence','valid']
                (target / 'landmarks.csv').write_bytes(csv_bytes(raw, columns=columns))
            points = (row for i in range(len(t.plan['frames'])) for row in coordinates(t, i))
            (directory / 'model_comparison.csv').write_bytes(csv_bytes(points))
            errors, averages = evaluate(t, labels.get(c, {}))
            if errors:
                (directory / 'manual.csv').write_bytes(csv_bytes(errors))
                (directory / 'errors.csv').write_bytes(csv_bytes(averages))
            if paths:
                filenames = {'original': 'original.mp4', **{n: FOLDERS[n] + '/analysis.mp4' for n in t.models}}
                if len(t.models) == 2:
                    filenames['comparison'] = 'comparison_2d.mp4'
                for kind, filename in filenames.items():
                    path = directory / filename
                    encode(path, t.plan['fps'], render_2d(paths[c], t, display, c, kind))
                    movies.append(path.relative_to(folder))
        (folder / 'summary.csv').write_bytes(csv_bytes(condition_summary(trials)))
        if paths and len(trials) == 3:
            for name in trials['N'].models:
                filename = Path('nap_' + FOLDERS[name] + '.mp4')
                encode(folder / filename, trials['N'].plan['fps'], nap_2d(paths, trials, display, name))
                movies.append(filename)
    return dest, [dest / p for p in movies]
