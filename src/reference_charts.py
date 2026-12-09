"""Charts and photo views for comparisons against a selected reference photo."""
from __future__ import annotations

import math

import cv2
import numpy as np
import plotly.graph_objects as go
from PIL import Image
from plotly.subplots import make_subplots

_BASELINE = "#4C91E8"
_COMPARISON = "#E45762"
_REFERENCE = "#888888"
_POSTURE_COLORS = {"N": _BASELINE, "A": "#D88A30", "P": "#35A88C"}
_METRIC_LABELS = {
    "hip_displacement_percent": "Change in foot-relative hip position (% of leg length)",
    "hip_relative_position": "Relative hip position (fraction of leg length)",
    "comparison_trunk_angle": "Trunk angle (°)",
    "delta_trunk_angle": "Trunk angle change from baseline (°)",
    "comparison_pelvic_angle": "ASIS–PSIS marker angle (2D, °)",
    "trunk_angle_deg": "Trunk angle (°)",
    "pelvic_angle_deg": "ASIS–PSIS marker angle (2D, °)",
    "trunk_delta_deg": "Trunk angle change (°)",
    "pelvic_delta_deg": "ASIS–PSIS marker angle change (2D, °)",
}
_POSTURE_REFERENCE = {
    "hip_relative_position": "baseline_hip_relative_position",
    "comparison_trunk_angle": "baseline_trunk_angle",
    "comparison_pelvic_angle": "baseline_pelvic_angle",
    "trunk_angle_deg": "baseline_trunk_angle",
    "pelvic_angle_deg": "baseline_pelvic_angle",
}
_SIDE_IDS = {"left": (11, 23, 25, 27, 29, 31), "right": (12, 24, 26, 28, 30, 32)}
_PATH = (0, 1, 2, 3, 4, 5, 3)
_DIRECTION = {"left": -1, "right": 1}


def _finite(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _styled(fig: go.Figure) -> go.Figure:
    fig.update_layout(
        template="none",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def _reference(fig: go.Figure, value: float | None, label: str, **axes) -> None:
    if value is not None:
        fig.add_hline(y=value, line_dash="dash", line_color=_REFERENCE,
                      annotation_text=label, exclude_empty_subplots=False, **axes)


def angle_figure(row: dict) -> go.Figure:
    """Compare actual angles in separate panels; missing measurements have no bar."""
    angles = [("Trunk angle (°)", _finite(row.get("baseline_trunk_angle")),
               _finite(row.get("comparison_trunk_angle")))]
    pelvic = (_finite(row.get("baseline_pelvic_angle")), _finite(row.get("comparison_pelvic_angle")))
    if any(value is not None for value in pelvic):
        angles.append(("ASIS–PSIS marker angle (2D, °)", *pelvic))

    fig = _styled(make_subplots(rows=1, cols=len(angles)))
    for col, (label, baseline, comparison) in enumerate(angles, start=1):
        fig.add_bar(x=["Baseline", "Comparison"], y=[baseline, comparison],
                    marker_color=[_BASELINE, _COMPARISON], showlegend=False,
                    hovertemplate="%{x}: %{y:.2f}°<extra></extra>", row=1, col=col)
        fig.update_yaxes(title_text=label, row=1, col=col)
        _reference(fig, baseline, "Baseline", row=1, col=col)
    return fig


def posture_figure(rows: list[dict], metric: str) -> go.Figure:
    """Plot one bar per comparison photo, labeled by its manual posture."""
    label = _METRIC_LABELS[metric]
    fig = _styled(go.Figure())
    indices = list(range(1, len(rows) + 1))
    postures = [row.get("posture", "") for row in rows]
    fig.add_bar(x=indices, y=[_finite(row.get(metric)) for row in rows],
                customdata=postures, marker_color=[_POSTURE_COLORS.get(p, _REFERENCE) for p in postures],
                hovertemplate=f"Photo %{{x}} (%{{customdata}})<br>{label}: %{{y:.2f}}<extra></extra>")
    fig.update_xaxes(title_text="Comparison photo (manual posture)", tickmode="array",
                     tickvals=indices, ticktext=postures)
    fig.update_yaxes(title_text=label)
    reference_key = _POSTURE_REFERENCE.get(metric)
    if reference_key is None:
        _reference(fig, 0, "Baseline (zero change)")
    else:
        values = (_finite(row.get(reference_key)) for row in rows)
        baseline = next((value for value in values if value is not None), None)
        if baseline is not None:
            _reference(fig, baseline, "Baseline")
        else:
            _reference(fig, 0, "Zero")
    return fig


def running_figure(frames: list[dict], metric: str, baseline_value: float | None) -> go.Figure:
    """Plot a running metric in timestamp order, retaining missing samples as gaps."""
    label = _METRIC_LABELS[metric]
    samples = []
    for frame in frames:
        timestamp = _finite(frame.get("timestamp_s"))
        if timestamp is not None:
            samples.append((timestamp, _finite(frame.get(metric))))
    samples.sort(key=lambda sample: sample[0])

    fig = _styled(go.Figure())
    fig.add_scatter(x=[t for t, _ in samples], y=[value for _, value in samples],
                    mode="lines+markers", marker_size=4, line_color=_COMPARISON, connectgaps=False,
                    hovertemplate=f"%{{x:.3f}} s<br>{label}: %{{y:.2f}}<extra></extra>")
    fig.update_xaxes(title_text="Time (s)")
    fig.update_yaxes(title_text=label)
    _reference(fig, _finite(baseline_value), "Baseline")
    return fig


def _xy(x: object, y: object) -> tuple[float, float] | None:
    x, y = _finite(x), _finite(y)
    return (x, y) if x is not None and y is not None else None


def _points(sample: dict, width: float, height: float) -> list[tuple[float, float] | None]:
    by_id = {}
    for row in sample.get("landmarks", ()):
        if row.get("valid"):
            point = _xy(row.get("x_px"), row.get("y_px"))
            if point is not None and 0 <= point[0] < width and 0 <= point[1] < height:
                by_id[row.get("landmark_id")] = point
    return [by_id.get(idx) for idx in _SIDE_IDS.get(sample.get("side"), (None,) * 6)]


def _anchor(sample: dict) -> tuple[int, float, float, float] | None:
    metrics = sample.get("metrics") or {}
    direction = _DIRECTION.get(sample.get("facing"))
    length = _finite(metrics.get("leg_length_px"))
    foot = _xy(metrics.get("foot_x_px"), metrics.get("foot_y_px"))
    if direction is None or length is None or length <= 0 or foot is None:
        return None
    return direction, length, *foot


def annotated_reference(image: np.ndarray, sample: dict, baseline_r: float | None = None) -> np.ndarray:
    """Return an RGB copy with annotations in the photo's original orientation."""
    view = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    height, width = view.shape[:2]
    points = [tuple(map(round, p)) if p is not None else None for p in _points(sample, width, height)]
    shoulder, hip = points[:2]
    white, gold, green = (255, 255, 255), (255, 202, 80), (79, 232, 170)
    if shoulder is not None and hip is not None and shoulder != hip:
        top = (hip[0], max(0, hip[1] - round(math.dist(shoulder, hip))))
        cv2.line(view, hip, top, white, 2, cv2.LINE_AA)

    anchor = _anchor(sample)
    baseline_r = _finite(baseline_r)
    if anchor is not None and baseline_r is not None and hip is not None:
        direction, length, foot_x, foot_y = anchor
        baseline_x = foot_x + direction * baseline_r * length
        if math.isfinite(baseline_x):
            x = round(max(0, min(width - 1, baseline_x)))
            start = (x, hip[1])
            cv2.line(view, (x, round(max(0, min(height - 1, foot_y)))), start, green, 2, cv2.LINE_AA)
            if start != hip:
                cv2.arrowedLine(view, start, hip, green, 2, cv2.LINE_AA, tipLength=0.2)

    markers = sample.get("markers") or {}
    asis, psis = markers.get("asis"), markers.get("psis")
    if asis is not None and psis is not None:
        a, b = _xy(*asis), _xy(*psis)
        if all(p is not None and 0 <= p[0] < width and 0 <= p[1] < height for p in (a, b)):
            cv2.line(view, tuple(map(round, a)), tuple(map(round, b)), green, 2, cv2.LINE_AA)
    for a, b in zip(_PATH, _PATH[1:]):
        if points[a] is not None and points[b] is not None:
            cv2.line(view, points[a], points[b], gold, 2, cv2.LINE_AA)
    for i, point in enumerate(points):
        if point is not None:
            cv2.circle(view, point, 5 if i < 4 else 3, gold, -1, cv2.LINE_AA)
    return view


def overlay_figure(
    baseline_bgr: np.ndarray, baseline_sample: dict,
    comparison_bgr: np.ndarray, comparison_sample: dict,
    *, opacity: float = .35, show_images: bool = True, show_skeleton: bool = True,
    baseline_r: float | None = None,
) -> go.Figure:
    """Overlay photos and selected-side skeletons, translating, scaling and mirroring only."""
    fig = _styled(go.Figure())
    fig.update_xaxes(title_text="Anterior position (leg lengths)", zeroline=False)
    fig.update_yaxes(title_text="Height above foot anchor (leg lengths)", zeroline=False,
                     scaleanchor="x", scaleratio=1)
    entries = []
    for image, sample, name, color in (
        (baseline_bgr, baseline_sample, "Baseline", _BASELINE),
        (comparison_bgr, comparison_sample, "Comparison", _COMPARISON),
    ):
        anchor = _anchor(sample)
        width, height = _finite(sample.get("width")), _finite(sample.get("height"))
        if anchor is None or width is None or height is None or min(width, height) <= 0:
            fig.add_annotation(text=f"{name} overlay unavailable: missing foot anchor, leg length, facing, or image size.",
                               x=.5, y=.5, xref="paper", yref="paper", showarrow=False)
            fig.update_xaxes(visible=False)
            fig.update_yaxes(visible=False)
            return fig
        entries.append((image, sample, name, color, anchor, width, height))

    bounds = [(0., 0.)]
    ref_x = _finite(baseline_r)
    for image, sample, name, color, (direction, length, foot_x, foot_y), width, height in entries:
        def normalize(x: float, y: float) -> tuple[float, float]:
            return direction * (x - foot_x) / length, (foot_y - y) / length

        points = [normalize(*p) if p is not None else None for p in _points(sample, width, height)]
        body = [p for p in points if p is not None]
        # Plotly positions the raster by its outer edges; landmark coordinates use pixel centers.
        left, top = normalize(-.5 if direction == 1 else width - .5, -.5)
        span_x, span_y = width / length, height / length
        bounds.extend(body or [(left, top), (left + span_x, top - span_y)])
        if show_images:
            h, w = image.shape[:2]
            ratio = min(1., 800 / max(w, h))
            raster = cv2.resize(image, (max(1, round(ratio*w)), max(1, round(ratio*h))),
                                interpolation=cv2.INTER_AREA) if ratio < 1 else image
            rgb = cv2.cvtColor(raster, cv2.COLOR_BGR2RGB)
            if direction == -1:
                rgb = cv2.flip(rgb, 1)
            fig.add_layout_image(source=Image.fromarray(rgb), x=left, y=top, xref="x", yref="y",
                                 sizex=span_x, sizey=span_y, xanchor="left", yanchor="top",
                                 sizing="stretch", opacity=opacity if name == "Baseline" else 1.,
                                 layer="below", name=name)
        if name == "Comparison" and show_skeleton and ref_x is not None and points[1] is not None:
            hip_x, hip_y = points[1]
            bounds.append((ref_x, hip_y))
            if abs(hip_x - ref_x) > 1e-6:
                fig.add_annotation(x=hip_x, y=hip_y, ax=ref_x, ay=hip_y, xref="x", yref="y",
                                   axref="x", ayref="y", text="", showarrow=True,
                                   arrowhead=2, arrowwidth=2, arrowcolor="#E9B44C")
        if show_skeleton and body:
            xs, ys = zip(*(points[i] or (None, None) for i in _PATH))
            fig.add_scatter(x=xs, y=ys, mode="lines+markers", name=name, connectgaps=False,
                            line={"color": color, "width": 3}, marker={"size": 7},
                            hovertemplate="Anterior: %{x:.3f}<br>Height: %{y:.3f}")

    if show_images:
        # Draw the comparison below the adjustable baseline layer.
        fig.layout.images = tuple(reversed(fig.layout.images))
    xs, ys = zip(*bounds)
    pad = .15
    fig.update_xaxes(range=[min(xs) - pad, max(xs) + pad], constrain="domain")
    fig.update_yaxes(range=[min(ys) - pad, max(ys) + pad], constrain="domain")
    return fig
