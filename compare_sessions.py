"""Compare per-session summaries, never align frames or mix units/views into a score."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import uuid

from form_analyzer import FRONT_METRICS, SIDE_METRICS
from session_logger import RunningStats, unit_for

COLUMNS = ('participant_id', 'trial_group_id', 'session_id', 'session_name', 'view_mode',
           'treadmill_speed_kmh', 'camera_side', 'metric', 'unit', 'count', 'mean', 'minimum', 'maximum', 'rom')


def compare(root, participant_id=None, trial_group_id=None):
    """Recompute from raw metrics.csv so even an interrupted session can be inspected."""
    results = []
    for metadata_path in sorted(Path(root).rglob('metadata.json')):
        metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
        if metadata.get('schema_version') != 2:
            continue
        if participant_id and metadata['participant_id'] != participant_id:
            continue
        if trial_group_id and metadata['trial_group_id'] != trial_group_id:
            continue
        mode = metadata['view_mode']
        if mode not in ('front', 'side'):
            raise ValueError(f'Unknown view in {metadata_path}')
        metrics = FRONT_METRICS if mode == 'front' else SIDE_METRICS
        stats = {metric: RunningStats() for metric in metrics}
        with (metadata_path.parent/'metrics.csv').open(newline='', encoding='utf-8') as stream:
            for row in csv.DictReader(stream):
                if row['view_mode'] != mode or row['session_id'] != metadata['session_id']:
                    raise ValueError(f'Mixed sessions/views in {metadata_path.parent}')
                for metric in metrics:
                    value = row.get(metric)
                    stats[metric].add(float(value) if value else float('nan'))
        config = metadata['configuration']
        for metric, stat in stats.items():
            results.append({key: metadata[key] for key in ('participant_id', 'trial_group_id', 'session_id', 'session_name', 'view_mode')} | dict(
                treadmill_speed_kmh=config.get('treadmill_speed_kmh'), camera_side=config.get('camera_side') if mode == 'side' else None,
                metric=metric, unit=unit_for(metric), **stat.summary()))
    return results


def export(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows({key: 'NaN' if value is None else value for key, value in row.items()} for row in rows)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent/'output'/'participants')
    parser.add_argument('--participant-id')
    parser.add_argument('--trial-group-id')
    parser.add_argument('--output', type=Path, help='Exclusive new CSV; existing files are never overwritten')
    args = parser.parse_args(argv)
    try:
        rows = compare(args.root, args.participant_id, args.trial_group_id)
        if not rows:
            raise ValueError('No matching schema-v2 sessions found')
        previous = None
        for row in rows:
            session = row['session_id']
            if session != previous:
                print(f"\n{row['participant_id']} / {row['trial_group_id']} / {row['view_mode'].upper()} / {session} / speed={row['treadmill_speed_kmh']} km/h")
                previous = session
            def fmt(value):
                return 'N/A' if value is None else f'{value:.4f}'
            print(f"  {row['metric']} [{row['unit']}]: n={row['count']} mean={fmt(row['mean'])} max={fmt(row['maximum'])} ROM={fmt(row['rom'])}")
        path = args.output or Path(__file__).resolve().parent/'output'/f'comparison_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}.csv'
        print(f'\nSaved: {export(rows, path)}')
        print('Separate trials only: no synchronization, 3D fusion, cross-unit differences or combined form score.')
        return 0
    except (OSError, ValueError, KeyError) as exc:
        print(f'ERROR: {exc}')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
