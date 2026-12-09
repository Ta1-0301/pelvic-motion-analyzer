"""Immutable participant-scoped N/A/P data; existing project sessions remain the owner."""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from threading import RLock

import cv2

from .data_export import csv_bytes, json_bytes, load_session, _validate_id
from .nap_analysis import LABELS, MARKER, validation_statistics
from .reference_images import decode_photo
from .reference_store import (_directory, _image, _publish, _published, _read_file, _record_id,
                              list_baselines, save_baseline)

# Streamlit serves sessions in one process; keep check + publication indivisible there.
_LOCK = RLock()
_METADATA = 'metadata.json'
RESULT_COLUMNS = ('participant_id', 'session_id', 'baseline_id', 'image_id', 'ground_truth_label',
                  'predicted_label', 'classification_status', 'baseline_pelvic_angle', 'comparison_pelvic_angle',
                  'delta_pelvic_angle', 'trunk_angle', 'hip_displacement_percent', 'measurement_quality',
                  'threshold_A', 'threshold_P', 'calibration_version', 'delta_uncertainty_deg', 'delta_trunk_angle',
                  'hip_relative_position', 'pose_quality_score', 'quality_flags', 'reason', 'mode', 'image_path')


def photo_fingerprint(data):
    """Hash EXIF-oriented decoded pixels, invariant to exact horizontal mirroring."""
    photo = decode_photo(data)
    if photo.suffix not in ('.jpg', '.png'):
        raise ValueError('このタブでは JPG・JPEG・PNG を使用してください。')
    image = photo.image
    shape = f'{image.shape[0]}x{image.shape[1]}:'.encode('ascii')
    return min(sha256(shape + image.tobytes()).hexdigest(), sha256(shape + cv2.flip(image, 1).tobytes()).hexdigest())


def _parent(root, participant, create=False):
    _validate_id(participant, 'participant_id')
    base = _directory(Path(root) / 'nap-validation', create=create)
    return _directory(base / sha256(participant.encode('ascii')).hexdigest(), create=create)


def records(root, participant, role):
    try:
        parent = _parent(root, participant)
    except FileNotFoundError:
        return []
    return [(path, item) for path, item in _published(parent, role + '-', _METADATA)
            if item.get('participant_id') == participant and item.get('record_id') == path.name and item.get('role') == role]


def _participant(root, session):
    return load_session(root, session)['participant_id']


def _baseline(root, participant, baseline_id):
    match = next((item for item in list_baselines(root, participant) if item['baseline_id'] == baseline_id and item.get('nap')), None)
    if match is None:
        raise ValueError('この被験者の N・A・P タブで登録した基準を選択してください。')
    return match


def _check_photos(root, participant, session_id, fingerprints, role):
    if len(set(fingerprints)) != len(fingerprints):
        raise ValueError('同じ画像（または完全な左右反転）がバッチ内に含まれています。')
    baselines = [b for b in list_baselines(root, participant) if b.get('nap')]
    training = [b for _, b in records(root, participant, 'training')]
    evaluation = [e for _, e in records(root, participant, 'evaluation')]
    forbidden = {s['fingerprint'] for b in training for s in b['photos']} | {e['fingerprint'] for e in evaluation}
    if role in ('training', 'evaluation'):
        forbidden.update(s['nap_fingerprint'] for b in baselines for s in b['samples'])
    if set(fingerprints) & forbidden:
        raise ValueError('基準・校正・評価で同一画像を共有できません。既に登録済みの校正・評価画像も重複登録できません。')
    input_sessions = {b['nap']['session_id'] for b in baselines} | {b['session_id'] for b in training}
    evaluation_sessions = {e['session_id'] for e in evaluation}
    if ((role in ('baseline', 'training') and session_id in evaluation_sessions)
            or (role == 'evaluation' and session_id in input_sessions)):
        raise ValueError('同じ測定セッションを基準・校正用と評価用の両方には使えません。')


def register_baseline(root, session_id, metadata, images):
    participant = _participant(root, session_id)
    with _LOCK:
        metadata = dict(metadata)
        samples = []
        for index, (sample, image) in enumerate(zip(metadata['samples'], images, strict=True)):
            ext, data = _image(image)
            samples.append(sample | {'nap_fingerprint': photo_fingerprint(data), 'image_path': f'sample-{index}{ext}',
                                     'camera_direction': sample['facing']})
        _check_photos(root, participant, session_id, [s['nap_fingerprint'] for s in samples], 'baseline')
        metadata.update(samples=samples, timestamp=datetime.now(timezone.utc).isoformat(),
                        nap=metadata['nap'] | {'session_id': session_id})
        landmarks = [dict(sample_index=i, captured_at=s['captured_at'], **lm)
                     for i, s in enumerate(samples) for lm in s['landmarks']]
        return save_baseline(root, participant, metadata=metadata, images=images, landmarks=landmarks)


def _destination(root, participant, role, session_id, baseline_id):
    now = datetime.now(timezone.utc)
    path = _parent(root, participant, create=True) / _record_id(role, now)
    stamp = dict(record_id=path.name, participant_id=participant, session_id=session_id,
                 baseline_id=baseline_id, timestamp=now.isoformat(), role=role)
    return path, stamp


def save_training(root, session_id, baseline_id, photos, images):
    participant = _participant(root, session_id)
    with _LOCK:
        baseline = _baseline(root, participant, baseline_id)
        entries, media = [], []
        for index, (photo, image) in enumerate(zip(photos, images, strict=True)):
            if photo['label'] not in LABELS:
                raise ValueError('校正画像の正解ラベルを指定してください。')
            if photo['sample']['side'] != baseline['aggregate']['side']:
                raise ValueError('基準と同じ解剖学的な側を撮影してください。')
            ext, data = _image(image)
            name = f'photo-{index}{ext}'
            media.append((name, data))
            entries.append(photo | {'image_path': name, 'fingerprint': photo_fingerprint(data)})
        _check_photos(root, participant, session_id, [s['fingerprint'] for s in entries], 'training')
        path, stamp = _destination(root, participant, 'training', session_id, baseline_id)
        with _publish(path) as tmp:
            for name, data in media:
                (tmp / name).write_bytes(data)
            (tmp / _METADATA).write_bytes(json_bytes(stamp | {'photos': entries}))
    return path


def save_calibration(root, session_id, baseline_id, training_ids):
    from .nap_analysis import fit_calibration

    participant = _participant(root, session_id)
    with _LOCK:
        baseline = _baseline(root, participant, baseline_id)
        library = {path.name: d for path, d in records(root, participant, 'training') if d['baseline_id'] == baseline_id}
        ids = sorted(set(training_ids))
        if not ids or any(ref not in library for ref in ids):
            raise ValueError('この基準に対応した校正写真のセットを選択してください。')
        for path, entry in records(root, participant, 'calibration'):
            if entry['baseline_id'] == baseline_id and entry['training_ids'] == ids:
                return path
        sets = [library[ref] for ref in ids]
        fit = fit_calibration(baseline['nap']['reference'], [s for batch in sets for s in batch['photos']])
        path, stamp = _destination(root, participant, 'calibration', session_id, baseline_id)
        inputs = sorted({baseline['nap']['session_id'], *(batch['session_id'] for batch in sets)})
        payload = stamp | fit | {'training_ids': ids, 'input_session_ids': inputs, 'calibration_version': path.name,
                                 'model': baseline['model'], 'baseline_reference': baseline['nap']['reference']}
        with _publish(path) as tmp:
            (tmp / _METADATA).write_bytes(json_bytes(payload))
    return path


def _verify_calibration(root, participant, baseline_id, calibration_id):
    if calibration_id is None:
        return None
    current = next((record for path, record in records(root, participant, 'calibration')
                    if path.name == calibration_id and record['baseline_id'] == baseline_id), None)
    if current is None:
        raise ValueError('この基準に対応する校正版がありません。')
    return current


def save_photo_result(root, session_id, baseline_id, *, image, sample, placement, result, truth, calibration_id,
                      settings, mirrored):
    participant = _participant(root, session_id)
    with _LOCK:
        _baseline(root, participant, baseline_id)
        version = _verify_calibration(root, participant, baseline_id, calibration_id)
        role = 'comparison' if truth is None else 'evaluation'
        ext, data = _image(image)
        fingerprint = photo_fingerprint(data)
        if role == 'evaluation':
            if truth not in LABELS or result['mode'] != MARKER or version is None:
                raise ValueError('精度評価の登録にはマーカーモード・校正版・正解ラベルが必要です。')
            if session_id in version['input_session_ids']:
                raise ValueError('基準・校正に使用していない別の測定セッションを選んでください。')
            _check_photos(root, participant, session_id, [fingerprint], role)
        path, stamp = _destination(root, participant, role, session_id, baseline_id)
        filename = f'image{ext}'
        row = result | {key: stamp[key] for key in ('participant_id', 'session_id', 'baseline_id')}
        row.update(image_id=path.name, image_path=filename, ground_truth_label=truth, calibration_version=calibration_id)
        with _publish(path) as tmp:
            (tmp / filename).write_bytes(data)
            (tmp / 'classification.csv').write_bytes(csv_bytes([row], RESULT_COLUMNS))
            (tmp / _METADATA).write_bytes(json_bytes(stamp | dict(row=row, fingerprint=fingerprint, sample=sample,
                                            placement=placement, settings=settings, mirrored=mirrored, calibration=version)))
    return path


def load_result(path, record):
    return decode_photo(_read_file(path / _image_suffix_from_row(record['row']))).image


def _image_suffix_from_row(row):
    name = row['image_path']
    if name not in ('image.jpg', 'image.jpeg', 'image.png'):
        raise ValueError('保存画像の名前が不正です。')
    return name


def validation_exports(rows):
    stats = validation_statistics(rows)
    if stats is None:
        return None, {}
    overview = {key: value for key, value in stats.items() if key not in ('matrix', 'classes')}
    return stats, {'evaluation_images.csv': csv_bytes(rows, RESULT_COLUMNS),
                   'validation_summary.csv': csv_bytes(overview), 'validation_by_class.csv': csv_bytes(stats['classes']),
                   'confusion_matrix.csv': csv_bytes(stats['matrix'])}


def save_validation_report(root, session_id, baseline_id, rows):
    participant = _participant(root, session_id)
    _baseline(root, participant, baseline_id)
    stats, tables = validation_exports(rows)
    if stats is None:
        raise ValueError('評価用の画像がありません。')
    path, stamp = _destination(root, participant, 'report', session_id, baseline_id)
    with _publish(path) as tmp:
        for name, data in tables.items():
            (tmp / name).write_bytes(data)
        (tmp / _METADATA).write_bytes(json_bytes(stamp | {'statistics': stats,
            'evaluations': [dict(image_id=r['image_id'], calibration_version=r['calibration_version'],
                                 participant_id=r['participant_id'], session_id=r['session_id']) for r in rows]}))
    return path


def save_video_result(root, session_id, baseline_id, *, rows, summary, provenance, validation=None):
    participant = _participant(root, session_id)
    _baseline(root, participant, baseline_id)
    _verify_calibration(root, participant, baseline_id, provenance.get('calibration_version'))
    path, stamp = _destination(root, participant, 'running', session_id, baseline_id)
    context = {key: stamp[key] for key in ('participant_id', 'session_id', 'baseline_id')}
    context['calibration_version'] = provenance.get('calibration_version')
    with _publish(path) as tmp:
        (tmp / 'running_frames.csv').write_bytes(csv_bytes([context | row for row in rows]))
        (tmp / 'running_summary.csv').write_bytes(csv_bytes(context | summary))
        if validation:
            overview = {key: value for key, value in validation.items() if key not in ('matrix', 'classes')}
            overview['labeled_frames'] = overview.pop('images')
            (tmp / 'running_validation.csv').write_bytes(csv_bytes(context | overview))
            (tmp / 'running_validation_by_class.csv').write_bytes(csv_bytes(validation['classes']))
            (tmp / 'running_confusion_matrix.csv').write_bytes(csv_bytes(validation['matrix']))
        (tmp / _METADATA).write_bytes(json_bytes(stamp | dict(summary=summary, provenance=provenance, validation=validation)))
    return path
