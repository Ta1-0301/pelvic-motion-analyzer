"""Phase 1 orchestration shared by the local browser app and integration tests."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from importlib.metadata import version
import math
from pathlib import Path
import platform

import cv2

from pose_estimator import PoseEstimator
from src.posture_analysis import AnalysisResult, analyze_postures
from src.video_processor import inspect_video, process_video
from src.visualization import annotated_preview

APP_VERSION = "0.1.0"
POSTURES = ("N", "A", "P")
MAX_ANALYSIS_FRAMES = 3600


@dataclass(frozen=True)
class AnalysisSettings:
    facing: str
    visible_side: str
    level_checked: bool
    confidence: float = 0.5
    smoothing_window: int = 5
    jump_speed: float = 4.0
    export_world: bool = False


@dataclass(frozen=True)
class VideoSelection:
    path: Path
    intervals: dict[str, tuple[float, float]]


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _representatives(sources, segments, result, side):
    metrics = {(row["posture"], row["frame_id"]): row for row in result.frames}
    selected = {}
    for source in sources:
        for label, (start, end) in source.intervals.items():
            mid = (start + end) / 2

            def score(frame):
                row = metrics[(label, frame.frame_id)]
                valid = sum(isinstance(row.get(key), (float, int)) and math.isfinite(row[key])
                            for key in ("hip_relative_position", "trunk_angle_deg"))
                return -valid, abs(frame.timestamp_s - mid), frame.frame_id

            selected[label] = (source.path, min(segments[label], key=score))
    results, warnings = {}, []
    rows_by_label = {label: [] for label in selected}
    for row in result.landmarks:
        label = row["posture"]
        if label in selected and int(row["frame_id"]) == selected[label][1].frame_id:
            rows_by_label[label].append(row)
    # Sequential replay obtains the exact decoded frame index, including for VFR clips.
    for source in sources:
        targets = {}
        for label in source.intervals:
            frame = selected[label][1]
            if getattr(frame, "image", None) is not None:
                results[label] = annotated_preview(frame.image, rows_by_label[label], metrics[label, frame.frame_id], side)
            else:
                targets.setdefault(frame.frame_id, []).append(label)
        if not targets:
            continue
        capture = cv2.VideoCapture(str(source.path))
        try:
            for index in range(max(targets) + 1):
                if index not in targets:
                    if not capture.grab():
                        break
                    continue
                ok, image = capture.read()
                if not ok:
                    break
                for label in targets[index]:
                    results[label] = annotated_preview(image, rows_by_label[label], metrics[label, index], side)
        finally:
            capture.release()
    for label in selected.keys() - results.keys():
        warnings.append(f"{label}: 代表フレームの再デコードに失敗しました。数値結果は保存されます。")
    info = {label: {"frame_id": frame.frame_id, "timestamp_s": frame.timestamp_s}
            for label, (_, frame) in selected.items() if label in results}
    return results, warnings, info


def run_static_analysis(sources: list[VideoSelection], settings: AnalysisSettings, model: Path, progress=None
                        ) -> tuple[AnalysisResult, dict, dict[str, bytes]]:
    labels = sorted(label for source in sources for label in source.intervals)
    if labels != sorted(POSTURES):
        raise ValueError("N・A・Pをそれぞれ1区間ずつ指定してください。")
    if not model.is_file():
        raise FileNotFoundError("モデルがありません。先に python main.py --download-model を実行してください。")
    probes = [inspect_video(source.path) for source in sources]
    # Switching framing between poses would invalidate the neutral reference. Matching
    # aspect ratio alone does not validate scale; document the fixed camera requirement.
    sources_metadata, warnings, segments = [], [], {}
    if not settings.level_checked:
        warnings.append("カメラの水平未確認。角度にカメラの傾きが含まれる可能性があります。")
    if len({(info.width, info.height) for info in probes}) > 1:
        warnings.append("動画の解像度が異なります。画角・ズーム・クロップ・被験者までの距離が揃っているか確認してください。")
    count = 0
    for index, (source, info) in enumerate(zip(sources, probes)):
        estimator = PoseEstimator(model, settings.confidence, export_world=settings.export_world)
        try:
            def report(fraction):
                if progress is not None:
                    progress(min(0.95, 0.95 * (index + max(0., min(1., fraction))) / len(sources)))

            processed = process_video(source.path, source.intervals, estimator, progress=report,
                                      frame_limit=MAX_ANALYSIS_FRAMES - count)
        finally:
            estimator.close()
        count += sum(len(frames) for frames in processed.segments.values())
        segments.update(processed.segments)
        video_warnings = list(processed.warnings)
        warnings.extend(f"{'/'.join(source.intervals)}: {warning}" for warning in video_warnings)
        sources_metadata.append({"intervals_s": source.intervals, "width": info.width, "height": info.height,
                                 "nominal_fps": info.fps, "nominal_duration_s": info.duration_s,
                                 "nominal_frame_count": info.frame_count, "sha256": _sha256(source.path),
                                 "warnings": video_warnings})
    result = analyze_postures(segments, facing=settings.facing, visible_side=settings.visible_side,
                              confidence=settings.confidence, smoothing_window=settings.smoothing_window,
                              jump_speed=settings.jump_speed)
    images, image_warnings, representatives = _representatives(sources, segments, result, settings.visible_side)
    metadata = {
        "software_version": APP_VERSION, "app": "Pelvic Motion Analyzer", "mode": "static_nap_phase_1",
        "python": platform.python_version(), "mediapipe_version": version("mediapipe"), "opencv_version": cv2.__version__,
        "model": {"name": model.name, "sha256": _sha256(model), "running_mode": "VIDEO", "processing_width": 640},
        "sources": sources_metadata, "settings": asdict(settings),
        "reference_leg_length_px": result.reference_leg_length_px, "representatives": representatives,
        "definitions": {
            "hip_relative_position": "facing * (hip_x - midpoint(heel_x,foot_index_x)) / N reference projected leg length, in a common image scale",
            "hip_displacement_percent": "100 * (posture median ratio - neutral median ratio)",
            "trunk_angle_deg": "degrees(atan2(facing * (shoulder_x-hip_x), hip_y-shoulder_y))",
            "pelvic_angle_deg": "not measured in Phase 1; always null/NaN",
            "landmarks": "MediaPipe normalized x,y,z with separate x_px/y_px; optional world_x/y/z are model estimates, not measured absolute coordinates",
            "quality": "foot movement advisory after a 0.02 image-width shift within an interval or versus the Neutral median; smoothing resets on missing values, non-increasing time or gaps over 0.5 s",
            "timestamp": "source-relative seconds; requested intervals are half-open [start,end)",
            "filter": "trailing moving average per interval, disabled at window=1; summary uses unfiltered valid frames",
        },
        "warnings": [*warnings, *result.warnings, *image_warnings],
    }
    if progress is not None:
        progress(1.)
    return result, metadata, images
