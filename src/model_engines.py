"""2D backends. Preserve source outputs separately from comparable image pixels."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from importlib.metadata import version
import math
from pathlib import Path
import sys
from time import perf_counter
from typing import Protocol

import cv2

from pose_estimator import DEFAULT_MODEL, PoseEstimator
from .reference_images import ImagePoseEstimator

MP, RT = 'MediaPipe Pose', 'RTMPose'
MODES = ('balanced', 'lightweight', 'performance')
SCHEMAS = {MP: 'BlazePose33', RT: 'HALPE26'}
# rtmlib 0.0.16 visualization/skeleton/halpe26.py (to_openpose=False).
# Foot index != hallux != small toe. Only compare heel across schemas.
PAIRS = {'shoulder': (11, 5), 'elbow': (13, 7), 'wrist': (15, 9), 'hip': (23, 11),
         'knee': (25, 13), 'ankle': (27, 15), 'heel': (29, 24),
         'foot_index': (31, None), 'big_toe': (None, 20), 'small_toe': (None, 22)}
MAP = {model: {f'{side}_{name}': ids[idx] + offset if ids[idx] is not None else None
               for name, ids in PAIRS.items() for offset, side in enumerate(('left', 'right'))}
       for idx, model in enumerate((MP, RT))}
COMMON = tuple(name for name in MAP[MP] if all(m[name] is not None for m in MAP.values()))
PIXELS = 'source px; origin top left; +x right, +y down'


def digest(path):
    with Path(path).open('rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest()


@dataclass
class PoseResult:
    frame_id: int
    timestamp_ms: float
    model_name: str
    model_version: str
    landmark_schema: str
    keypoints: dict
    confidence: dict
    valid: bool
    coordinate_system: str
    image_width: int
    image_height: int
    inference_time_ms: float
    raw: list[dict]
    error: str | None

    def point(self, name):
        xy = self.keypoints[name]
        return xy if all(map(math.isfinite, xy)) else None


class Engine(Protocol):
    def estimate_image(self, image) -> PoseResult: ...
    def estimate_frame(self, image, frame_id: int, timestamp_ms: float) -> PoseResult: ...
    def get_model_info(self) -> dict: ...
    def close(self) -> None: ...


def adapt(model, release, image, frame_id, stamp, ms, raw, threshold, mirrored=False, error=None):
    h, w = image.shape[:2]
    expected = 33 if model == MP else 26
    if len(raw) != expected:
        error = error or ('schema_mismatch' if raw else 'no_person')
    for i, row in enumerate(raw):
        x, y = row['x'], row['y']
        if model == MP:
            x, y = x * w, y * h
            scores = (row['visibility'], row['presence'])
        else:
            scores = (row['score'],)
        if mirrored:
            x = w - 1 - x
        score = min(scores) if all(s is not None and math.isfinite(s) for s in scores) else math.nan
        row.update(landmark_id=i, x_px=x, y_px=y, confidence=score,
                   valid=bool(not error and 0 <= x < w and 0 <= y < h and score >= threshold))
    points, confidence = {}, {}
    for name, index in MAP[model].items():
        row = raw[index] if index is not None and index < len(raw) else None
        points[name] = (row['x_px'], row['y_px']) if row and row['valid'] else (math.nan, math.nan)
        confidence[name] = row['confidence'] if row else math.nan
    valid = any(math.isfinite(points[name][0]) for name in COMMON)
    return PoseResult(frame_id, stamp, model, release, SCHEMAS[model], points, confidence, valid,
                      PIXELS, w, h, ms, raw, error if valid else error or 'no_trusted_joints')


class BaseEngine:
    def get_model_info(self):
        return self.info.copy()

    def estimate_image(self, image):
        return self._run(image, -1, 0.)

    def estimate_frame(self, image, frame_id, timestamp_ms):
        return self._run(image, frame_id, timestamp_ms)

    def _run(self, image, frame_id, stamp):
        start = perf_counter()
        try:
            raw, error = self._infer(cv2.flip(image, 1) if self.mirrored else image, stamp, frame_id == -1)
        except (MemoryError, ImportError):
            raise
        except Exception as exc:
            raw, error = [], f'{type(exc).__name__}: {exc}'
        return adapt(self.name, self.info['version'], image, frame_id, stamp,
                     (perf_counter() - start) * 1000, raw, self.threshold, self.mirrored, error)


class MediaPipeEngine(BaseEngine):
    name = MP

    def __init__(self, threshold=.5, mirrored=False, model=DEFAULT_MODEL):
        self.threshold, self.mirrored, self.model = threshold, mirrored, model
        self.info = dict(name=MP, version=version('mediapipe'), schema=SCHEMAS[MP], sha256=digest(model),
                         file=Path(model).name, width_limit=640, device='cpu', raw_xy='normalized',
                         score='min(visibility,presence)', modes=['VIDEO', 'IMAGE'])
        self.video = self.photo = None

    def estimate_frame(self, image, frame_id, timestamp_ms):
        if self.video is None:
            self.video = PoseEstimator(self.model, self.threshold, export_world=True)
        return super().estimate_frame(image, frame_id, timestamp_ms)

    def estimate_image(self, image):
        if self.photo is None:
            self.photo = ImagePoseEstimator(self.model, self.threshold)
        return super().estimate_image(image)

    def _infer(self, image, stamp, photo):
        estimator = self.photo if photo else self.video
        points = estimator.estimate(image) if photo else estimator.estimate(image, stamp)
        rows = [asdict(p) for p in points or []]
        for row, point in zip(rows, getattr(estimator, 'last_world_landmarks', None) or []):
            row.update({f'world_{k}': v for k, v in asdict(point).items()})
        return rows, estimator.last_error

    def close(self):
        for estimator in (self.video, self.photo):
            if estimator:
                estimator.close()


def cuda_status():
    try:
        import onnxruntime as ort
        if 'CUDAExecutionProvider' in ort.get_available_providers():
            return True, 'CUDA候補あり。モデル読込時に実際のプロバイダーを確認します。'
        return False, 'CUDAExecutionProvider がないため CPU のみ。GPU 版 ONNX Runtime が必要です。'
    except Exception as exc:
        return False, f'ONNX Runtime を読み込めません: {exc}'


class RTMPoseEngine(BaseEngine):
    name = RT

    def __init__(self, threshold=.5, mirrored=False, mode='balanced', device='cpu'):
        if mode not in MODES or device not in ('cpu', 'cuda'):
            raise ValueError('Invalid RTMPose configuration')
        if device == 'cuda' and not cuda_status()[0]:
            raise RuntimeError('CUDA 未対応。CPU を選んでください。')
        # Local --no-deps wheel avoids installing two conflicting cv2 distributions.
        vendor = str(Path(__file__).resolve().parents[1] / '.rtm-lib')
        if vendor not in sys.path:
            sys.path.append(vendor)
        try:
            from rtmlib import BodyWithFeet
            import onnxruntime as ort
            self.body = BodyWithFeet(mode=mode, backend='onnxruntime', device=device, to_openpose=False)
        except Exception as exc:
            raise RuntimeError(f'RTMPose 読込失敗。README の導入手順、モデル取得用通信、CPU 設定を確認: {exc}') from exc
        self.threshold, self.mirrored = threshold, mirrored
        models = [self.body.det_model, self.body.pose_model]
        providers = [m.session.get_providers()[0] for m in models]
        if device == 'cuda' and providers != ['CUDAExecutionProvider'] * 2:
            raise RuntimeError('CUDA 初期化失敗。CUDA/cuDNN を確認するか CPU に切り替えてください。')
        self.info = dict(name=RT, version=version('rtmlib'), schema=SCHEMAS[RT], mode=mode, device=device,
                         providers=providers, onnxruntime=ort.__version__, raw_xy='px', score='SimCC score',
                         weights={Path(m.onnx_model).name: digest(m.onnx_model) for m in models})

    def _infer(self, image, stamp, photo):
        # BodyWithFeet normally runs a full-image pose even on zero boxes. Never
        # infer that fallback person or pick a different runner on ambiguous frames.
        boxes = self.body.det_model(image)
        if boxes is None or not len(boxes):
            return [], 'no_person'
        if len(boxes) != 1:
            return [], 'multiple_people'
        xy, scores = self.body.pose_model(image, bboxes=boxes)
        if xy.shape != (1, 26, 2) or scores.shape != (1, 26):
            return [], 'schema_mismatch'
        return [dict(x=float(x), y=float(y), score=float(s)) for (x, y), s in zip(xy[0], scores[0])], None

    def close(self):
        self.body = None
