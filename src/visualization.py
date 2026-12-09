"""Offline Plotly charts and single-frame OpenCV preview for N/A/P Phase 1."""
from __future__ import annotations

import math
from numbers import Integral

import cv2
import numpy as np
import plotly.graph_objects as go


_HIP = "hip_relative_position"
_TRUNK = "trunk_angle_deg"
_SUMMARY_LABELS = {
    _HIP: "Relative hip position (unitless)",
    "hip_displacement_percent": "Hip displacement (%)",
    _TRUNK: "Trunk angle (deg)",
    "trunk_delta_deg": "Trunk angle change (deg)",
}
_TIMELINE_LABELS = {
    _HIP: _SUMMARY_LABELS[_HIP],
    f"{_HIP}_smoothed": "Smoothed relative hip position (unitless)",
    _TRUNK: _SUMMARY_LABELS[_TRUNK],
    f"{_TRUNK}_smoothed": "Smoothed trunk angle (deg)",
}
_POSTURE_COLORS = {"N": "#0072B2", "A": "#D55E00", "P": "#009E73"}

# MediaPipe Pose Landmarker connections (no MediaPipe runtime needed to draw).
_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28),
    (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32),
)
_JOINT_COLORS = {
    11: (255, 200, 60), 12: (255, 200, 60),  # Shoulder
    23: (0, 185, 255), 24: (0, 185, 255),   # Hip
    25: (90, 235, 110), 26: (90, 235, 110),  # Knee
    27: (235, 105, 235), 28: (235, 105, 235),  # Ankle
}


def _finite(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _color(posture: str) -> str:
    return _POSTURE_COLORS.get(posture, "#7F7F7F")


def _figure(x_label: str, y_label: str) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        template="none",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis_title=x_label,
        yaxis_title=y_label,
    )
    return fig


def bar_figure(summary: list[dict], metric: str) -> go.Figure:
    """Plot one summary row per posture, in input order, without rescaling values.

    Each row has a ``posture`` string (normally N/A/P) and a value keyed by
    the selected metric: hip_relative_position, hip_displacement_percent,
    trunk_angle_deg, or trunk_delta_deg. Missing/nonfinite values have no bar.
    """
    if metric not in _SUMMARY_LABELS:
        raise ValueError(f"Unsupported summary metric: {metric!r}")
    label = _SUMMARY_LABELS[metric]
    fig = _figure("Posture", label)
    postures = [row["posture"] for row in summary]
    fig.add_bar(
        x=postures,
        y=[_finite(row.get(metric)) for row in summary],
        marker_color=[_color(posture) for posture in postures],
        hovertemplate=f"%{{x}}<br>{label}: %{{y:.3f}}<extra></extra>",
    )
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=postures)
    return fig


def timeline_figure(frames: list[dict], metric: str, *, compare_smoothing: bool = False) -> go.Figure:
    """Plot each posture separately in source time, leaving invalid samples as gaps."""
    if metric not in _TIMELINE_LABELS:
        raise ValueError(f"Unsupported timeline metric: {metric!r}")
    smoothed = f"{metric}_smoothed"
    series = ((metric, " 生値", "dot"), (smoothed, " 平滑化", "solid")) if (
        compare_smoothing and smoothed in _TIMELINE_LABELS
    ) else ((metric, "", "solid"),)
    fig = _figure("Time (s)", _TIMELINE_LABELS[metric])
    groups = {}
    for row in frames:
        timestamp = _finite(row.get("timestamp"))
        if timestamp is not None:
            groups.setdefault(row["posture"], []).append((timestamp, row))
    for posture, samples in groups.items():
        timestamps, rows = zip(*sorted(samples, key=lambda sample: sample[0]))
        for key, suffix, dash in series:
            label = _TIMELINE_LABELS[key]
            fig.add_scatter(
                x=timestamps, y=[_finite(row.get(key)) for row in rows],
                customdata=[row["frame_id"] for row in rows], name=f"{posture}{suffix}",
                mode="lines+markers" if len(rows) == 1 else "lines", line={"color": _color(posture), "dash": dash},
                connectgaps=False,
                hovertemplate=f"Time: %{{x:.3f}} s<br>Frame: %{{customdata}}<br>{label}: %{{y:.3f}}",
            )
    fig.update_layout(legend_title_text="Posture")
    return fig


def annotated_preview(
    image: np.ndarray, landmark_rows: list[dict], frame_metrics: dict, visible_side: str,
) -> bytes:
    """Return a PNG of an 8-bit BGR image without mutating the input.

    Supply rows for one frame only: integer MediaPipe landmark_id (0-32),
    x_px/y_px in the input image, and boolean valid (confidence accepted).
    frame_metrics may contain trunk_angle_deg and hip_relative_position;
    missing/nonfinite values read N/A. visible_side is 'left' or 'right'
    (anatomical), used to draw the image-vertical reference from the hip
    when the visible shoulder and hip are both accepted and distinct.
    """
    if visible_side not in ("left", "right"):
        raise ValueError("visible_side must be 'left' or 'right'")
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or not image.size:
        raise ValueError("image must be a nonempty uint8 BGR array")
    view = image.copy()
    height, width = view.shape[:2]
    points = {}
    for row in landmark_rows:
        landmark_id = row["landmark_id"]
        valid = row["valid"]
        if not isinstance(landmark_id, Integral) or not 0 <= landmark_id <= 32:
            continue
        if not isinstance(valid, (bool, np.bool_)) or not valid:
            continue
        x, y = _finite(row["x_px"]), _finite(row["y_px"])
        if x is not None and y is not None and 0 <= x < width and 0 <= y < height:
            points[landmark_id] = min(round(x), width - 1), min(round(y), height - 1)

    for a, b in _CONNECTIONS:
        if a in points and b in points:
            cv2.line(view, points[a], points[b], (180, 180, 180), 2, cv2.LINE_AA)
    shoulder_id, hip_id = (11, 23) if visible_side == "left" else (12, 24)
    shoulder, hip = points.get(shoulder_id), points.get(hip_id)
    if shoulder is not None and hip is not None and shoulder != hip:
        tip = (hip[0], max(0, hip[1] - round(math.dist(shoulder, hip))))
        if tip != hip:
            cv2.line(view, hip, tip, (255, 255, 255), 1, cv2.LINE_AA)
    for landmark_id, point in points.items():
        color = _JOINT_COLORS.get(landmark_id, (180, 180, 180))
        cv2.circle(view, point, 5 if landmark_id in _JOINT_COLORS else 2, color, -1, cv2.LINE_AA)

    trunk = _finite(frame_metrics.get(_TRUNK))
    relative_hip = _finite(frame_metrics.get(_HIP))
    hip_delta = _finite(frame_metrics.get("hip_displacement_percent"))
    trunk_text = "N/A" if trunk is None else f"{trunk:.1f} deg"
    hip_text = "N/A" if relative_hip is None else f"{relative_hip:.3f}"
    delta_text = "N/A" if hip_delta is None else f"{hip_delta:+.1f}%"
    for y, text in ((20, f"Trunk angle: {trunk_text}"), (40, f"Relative hip: {hip_text}"),
                    (60, f"Hip change vs N: {delta_text}")):
        for color, thickness in (((0, 0, 0), 3), ((255, 255, 255), 1)):
            cv2.putText(view, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, .5, color, thickness, cv2.LINE_AA)

    ok, png = cv2.imencode(".png", view)
    if not ok:
        raise RuntimeError("Could not encode the annotated preview as PNG")
    return png.tobytes()
