"""MediaPipe entry points for the separate reference measurement protocol."""
from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime, timezone
from hashlib import file_digest, sha256
from importlib.metadata import version
from pathlib import Path

import cv2

from pose_estimator import DEFAULT_MODEL, PoseEstimator
from .posture_analysis import FramePose
from .reference_analysis import (METHOD_VERSION, ReferenceSettings, aggregate_baseline, analyze_sample,
                                 compare_sample, compare_running, scale_warnings, setup_warnings, warning_text)
from .reference_images import BLUR_THRESHOLD, ImagePoseEstimator, blur_score, decode_photo
from .video_processor import inspect_video, process_video

MAX_PHOTOS = 8
MAX_PHOTO_BATCH_BYTES = 80 * 1024 * 1024


def _model_metadata(path, mode):
    with Path(path).open('rb') as model:
        digest = file_digest(model, 'sha256').hexdigest()
    return dict(sha256=digest, filename=Path(path).name, mode=mode, mediapipe=version('mediapipe'))


def _metadata(settings, model, mode, warnings):
    return dict(method_version=METHOD_VERSION, settings=asdict(settings), model=_model_metadata(model, mode),
                analyzed_at=datetime.now(timezone.utc).isoformat(), warnings=warnings,
                foot_reference='midpoint(heel, foot_index), selected anatomical side',
                scale_method='per-image projected hip-knee + knee-ankle length',
                camera_roll_correction=False)


def _capture_time(manual, exif):
    if not manual or not manual.strip():
        return exif
    try:
        value = manual.strip()
        # Require a time, not date alone (the time of day is then unknown).
        if 'T' not in value and ' ' not in value:
            raise ValueError
        return datetime.fromisoformat(value).isoformat()
    except ValueError as error:
        raise ValueError('撮影日時を 2026-12-02T14:30:00 の形式で入力してください。タイムゾーンは任意です。') from error


def estimate_oriented(estimator, image, mirrored, *args):
    """Detect on unmirrored pixels; return anatomical IDs in the input image coordinate system."""
    if not mirrored:
        return estimator.estimate(image, *args)
    width = image.shape[1]
    points = estimator.estimate(cv2.flip(image, 1), *args)
    return None if points is None else [replace(point, x=(width - 1) / width - point.x) for point in points]


def analyze_photos(inputs, settings, model=DEFAULT_MODEL, progress=None, *, mirrored=False):
    """inputs: list of (original bytes, markers or None, manual ISO capture time or None)."""
    if not 1 <= len(inputs) <= MAX_PHOTOS or sum(len(data) for data, _, _ in inputs) > MAX_PHOTO_BATCH_BYTES:
        raise ValueError(f'画像は1〜{MAX_PHOTOS}枚、合計80 MiBまで指定できます。')
    model = Path(model)
    if not model.is_file():
        raise FileNotFoundError('モデルがありません。python main.py --download-model を実行してください。')
    estimator = ImagePoseEstimator(model, confidence=settings.confidence)
    images, samples = [], []
    try:
        for index, (data, markers, manual_date) in enumerate(inputs):
            photo = decode_photo(data)
            stamp = _capture_time(manual_date, photo.captured_at)
            landmarks = estimate_oriented(estimator, photo.image, mirrored)
            h, w = photo.image.shape[:2]
            pose = FramePose(index, 0.0, w, h, landmarks, error=estimator.last_error)
            sharpness = blur_score(photo.image)
            sample = analyze_sample(pose, settings, markers=markers, captured_at=stamp, blur=sharpness,
                                    blurry=sharpness < BLUR_THRESHOLD)
            sample['source_sha256'] = sha256(data).hexdigest()
            samples.append(sample)
            images.append((photo.suffix, data))
            if progress:
                progress((index + 1) / len(inputs))
    finally:
        estimator.close()
    return samples, images


def prepare_baseline(inputs, settings: ReferenceSettings, model=DEFAULT_MODEL, progress=None):
    samples, images = analyze_photos(inputs, settings, model, progress)
    aggregate = aggregate_baseline(samples)
    warnings = setup_warnings(settings) + warning_text({flag for s in samples for flag in s['quality_flags']})
    if any(s['captured_at'] is None for s in samples):
        warnings.append('撮影日時の不明な画像があります。EXIFがない場合は手動入力できます。')
    representative = samples[aggregate['representative_index']]
    for sample in samples:
        warnings.extend(scale_warnings(representative, [sample]))
    metadata = _metadata(settings, model, 'IMAGE', list(dict.fromkeys(warnings)))
    metadata.update(aggregate=aggregate, samples=samples, blur_warning_threshold=BLUR_THRESHOLD)
    landmarks = [dict(sample_index=i, captured_at=s['captured_at'], **lm)
                 for i, s in enumerate(samples) for lm in s['landmarks']]
    return metadata, images, landmarks


def _baseline_data(baseline, settings):
    if not baseline:
        raise ValueError('先に基準姿勢を登録・選択してください。')
    if baseline['method_version'] != METHOD_VERSION:
        raise ValueError('この計算バージョンと互換性のある基準姿勢を登録してください。')
    aggregate = baseline['aggregate']
    if settings.side != aggregate['side']:
        raise ValueError('基準と同じ解剖学的な側を撮影してください。')
    return aggregate, baseline['samples'][aggregate['representative_index']]


def _model_warning(baseline, metadata):
    if any(baseline['model'][key] != metadata['model'][key] for key in ('sha256', 'mediapipe')):
        metadata['warnings'].append('基準と解析のモデルまたはMediaPipeの版が異なります。比較には同じ版での再登録を推奨します。')


def evaluate_photo(baseline, item, settings: ReferenceSettings, posture, model=DEFAULT_MODEL, progress=None):
    aggregate, representative = _baseline_data(baseline, settings)
    if posture not in ('N', 'A', 'P'):
        raise ValueError('N・A・P ラベルを選択してください。')
    samples, images = analyze_photos([item], settings, model, progress)
    sample = samples[0]
    row = compare_sample(aggregate, sample, posture=posture)
    warnings = list(baseline.get('warnings', ())) + setup_warnings(settings, baseline['settings'])
    warnings += warning_text(sample['quality_flags']) + scale_warnings(representative, samples)
    metadata = _metadata(settings, model, 'IMAGE', list(dict.fromkeys(warnings)))
    _model_warning(baseline, metadata)
    metadata.update(image_type='photo', posture=posture, sample=sample, blur_warning_threshold=BLUR_THRESHOLD)
    return metadata, [row], [row], sample['landmarks'], images[0]


def evaluate_running(baseline, path, settings: ReferenceSettings, interval=None, model=DEFAULT_MODEL, progress=None):
    aggregate, representative = _baseline_data(baseline, settings)
    info = inspect_video(path)
    interval = interval or (0., info.duration_s)
    estimator = PoseEstimator(model, confidence=settings.confidence)
    try:
        video = process_video(path, {'run': interval}, estimator, progress=progress, require_constant_rate=True)
    finally:
        estimator.close()
    rows, landmarks, stats = compare_running(aggregate, video.segments['run'], settings)
    flags = {flag for row in rows for flag in row['quality_flags']}
    samples = [{'width': frame.width, 'metrics': {'leg_length_px': row['comparison_leg_length_px']}}
               for frame, row in zip(video.segments['run'], rows)]
    warnings = list(baseline.get('warnings', ())) + setup_warnings(settings, baseline['settings']) + video.warnings
    warnings += warning_text(flags) + scale_warnings(representative, samples)
    if any(s['count'] / len(rows) < .8 for s in stats[:4]):
        warnings.append('有効フレームが80%未満の指標があります。代表値を走行全体に一般化しないでください。')
    summary = {key: value for key, value in rows[0].items() if key.startswith('baseline_')}
    summary.update(image_type='running_video', frame_count=len(rows), baseline_pelvic_angle=aggregate['pelvic_angle_deg'],
                   comparison_pelvic_angle=None, delta_pelvic_angle=None, posture=None)
    for stat in stats:
        metric = stat['metric']
        summary[metric] = stat['mean']
        summary.update({f'{metric}_{key}': stat[key] for key in ('min', 'max', 'stddev', 'count')})
    summary['quality_flags'] = sorted(flags)
    metadata = _metadata(settings, model, 'VIDEO', list(dict.fromkeys(warnings)))
    _model_warning(baseline, metadata)
    with Path(path).open('rb') as source:
        digest = file_digest(source, 'sha256').hexdigest()
    metadata.update(image_type='running_video', source_sha256=digest, video_info=asdict(info),
                    selected_interval_s=interval, statistics=stats, grouping=None,
                    pose_detection_rate=sum(f.landmarks is not None for f in video.segments['run']) / len(rows))
    return metadata, [summary], rows, landmarks
