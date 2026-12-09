"""Regression tests for the standalone reference comparison views."""
import base64
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from src.reference_charts import (
    angle_figure,
    annotated_reference,
    overlay_figure,
    posture_figure,
    running_figure,
)


def _sample(*, scale=1, facing="right", side="left", shoulder_shift=0):
    width, height = 80 * scale, 100 * scale

    def x_px(x):
        x *= scale
        return x if facing == "right" else width - 1 - x

    offset = int(side == "right")
    landmarks = [
        {"landmark_id": i + offset, "x_px": x_px(x), "y_px": y * scale, "valid": True}
        for i, x, y in ((11, 45 + shoulder_shift, 15), (23, 38, 43), (25, 44, 62),
                        (27, 34, 80), (29, 31, 85), (31, 41, 85))
    ]
    return {
        "width": width, "height": height, "facing": facing, "side": side, "landmarks": landmarks,
        "metrics": {"hip_relative_position": .05, "trunk_angle_deg": 14., "leg_length_px": 40 * scale,
                    "foot_x_px": x_px(36), "foot_y_px": 85 * scale, "pelvic_angle_deg": None},
        "markers": None,
    }


def _photo(sample):
    return np.full((sample["height"], sample["width"], 3), (11, 22, 33), dtype=np.uint8)


def test_angle_panels_keep_actual_values_and_separate_references():
    fig = angle_figure({"baseline_trunk_angle": 6, "comparison_trunk_angle": -3,
                        "baseline_pelvic_angle": -12, "comparison_pelvic_angle": None})
    assert [list(trace.y) for trace in fig.data] == [[6, -3], [-12, None]]
    assert [(s.yref, s.y0, s.line.dash) for s in fig.layout.shapes] == [
        ("y", 6, "dash"), ("y2", -12, "dash"),
    ]
    trunk_only = angle_figure({"comparison_trunk_angle": 0})
    assert len(trunk_only.data) == 1
    assert list(trunk_only.data[0].y) == [None, 0]
    assert not trunk_only.layout.shapes


def test_posture_preserves_repeated_labels_and_missing_measurements():
    rows = [{"posture": "A", "hip_displacement_percent": 8},
            {"posture": "A", "hip_displacement_percent": -1}, {"posture": "P"}]
    fig = posture_figure(rows, "hip_displacement_percent")
    assert len(set(fig.data[0].x)) == 3
    assert list(fig.layout.xaxis.ticktext) == ["A", "A", "P"]
    assert list(fig.data[0].y) == [8, -1, None]
    assert fig.layout.shapes[0].y0 == 0
    assert fig.layout.shapes[0].line.dash == "dash"
    angle = posture_figure([{"posture": "N", "comparison_trunk_angle": 5, "baseline_trunk_angle": 3}],
                           "comparison_trunk_angle")
    assert angle.layout.shapes[0].y0 == 3


@pytest.mark.parametrize(("metric", "baseline", "units"), [
    ("hip_displacement_percent", 0, "%"), ("comparison_trunk_angle", 12, "°"),
])
def test_running_keeps_timestamped_gaps(metric, baseline, units):
    frames = [{"timestamp_s": .4, metric: 0}, {"timestamp_s": .1, metric: 5},
              {"timestamp_s": .2, metric: None}, {"timestamp_s": .3, metric: float("nan")},
              {"timestamp_s": None, metric: 7}]
    fig = running_figure(frames, metric, baseline)
    trace = fig.data[0]
    assert list(trace.x) == [.1, .2, .3, .4]
    assert list(trace.y) == [5, None, None, 0]
    assert trace.connectgaps is False
    assert units in fig.layout.yaxis.title.text
    assert fig.layout.shapes[0].y0 == baseline
    assert fig.layout.shapes[0].line.dash == "dash"


def test_overlay_mirrors_raster_and_matches_normalized_joint_coordinates():
    base = _sample()
    other = _sample(scale=2, facing="left", side="right")
    photos = [_photo(sample) for sample in (base, other)]
    # Put a distinctive pixel at the hip of both photos; decode and locate it in Plotly space.
    for photo, sample in zip(photos, (base, other)):
        hip = sample["landmarks"][1]
        photo[hip["y_px"], hip["x_px"]] = (0, 0, 255)

    fig = overlay_figure(photos[0], base, photos[1], other, opacity=.55)
    baseline_trace, comparison_trace = fig.data
    np.testing.assert_allclose(baseline_trace.x, comparison_trace.x)
    np.testing.assert_allclose(baseline_trace.y, comparison_trace.y)
    assert baseline_trace.line.color != comparison_trace.line.color
    assert fig.layout.yaxis.scaleanchor == "x"
    assert list(baseline_trace.x[:2]) == pytest.approx([.225, .05])
    assert list(baseline_trace.y[:2]) == pytest.approx([1.75, 1.05])

    assert [layer.name for layer in fig.layout.images] == ['Comparison', 'Baseline']
    for photo_layer, trace, sample in zip(reversed(fig.layout.images), fig.data, (base, other)):
        rgb = np.asarray(Image.open(BytesIO(base64.b64decode(photo_layer.source.split(",", 1)[1]))))
        row, col = np.argwhere(np.all(rgb == (255, 0, 0), axis=2))[0]
        assert col == 38 * (sample["width"] // 80)
        assert photo_layer.sizex == pytest.approx(2)
        assert photo_layer.sizey == pytest.approx(2.5)
        assert photo_layer.opacity == (.55 if photo_layer.name == 'Baseline' else 1.)
        assert photo_layer.x + (col + .5) * photo_layer.sizex / sample["width"] == pytest.approx(trace.x[1])
        assert photo_layer.y - (row + .5) * photo_layer.sizey / sample["height"] == pytest.approx(trace.y[1])


def test_overlay_retains_trunk_differences_and_invalid_joint_gaps():
    base = _sample()
    other = _sample(shoulder_shift=-10)
    other["landmarks"][2]["valid"] = False
    fig = overlay_figure(_photo(base), base, _photo(other), other, show_images=False, baseline_r=-.1)
    assert not fig.layout.images
    arrow, = fig.layout.annotations
    assert (arrow.ax, arrow.x) == pytest.approx((-.1, .05))
    first, second = fig.data
    assert first.x[1] == second.x[1]  # Hip agrees, but shoulder doesn't.
    assert first.x[0] - second.x[0] == pytest.approx(.25)
    assert second.x[2] is None and second.y[2] is None
    assert second.connectgaps is False
    photos_only = overlay_figure(_photo(base), base, _photo(other), other, show_skeleton=False)
    assert not photos_only.data and len(photos_only.layout.images) == 2


@pytest.mark.parametrize(("key", "value"), [
    ("leg_length_px", 0), ("foot_x_px", None), ("foot_y_px", float("nan")),
])
def test_missing_overlay_anchor_yields_annotated_empty_figure(key, value):
    sample, other = _sample(), _sample()
    other["metrics"][key] = value
    fig = overlay_figure(_photo(sample), sample, _photo(other), other)
    assert not fig.data and not fig.layout.images
    assert "Comparison overlay unavailable" in fig.layout.annotations[0].text


def test_annotation_returns_rgb_and_draws_only_valid_selected_landmarks_and_guides():
    sample = _sample(facing="left", side="right")
    sample["landmarks"][2]["valid"] = False
    sample["landmarks"].append({"landmark_id": 25, "x_px": 60, "y_px": 40, "valid": True})
    sample["markers"] = {"asis": [53, 30], "psis": [65, 30]}
    photo = _photo(sample)
    view = annotated_reference(photo, sample, baseline_r=-.2)
    assert tuple(photo[0, 0]) == (11, 22, 33)
    assert tuple(view[0, 0]) == (33, 22, 11)
    assert tuple(view[43, 41]) == (255, 202, 80)  # Selected hip
    assert tuple(view[62, 35]) == (33, 22, 11)  # Invalid selected knee
    assert tuple(view[40, 60]) == (33, 22, 11)  # Valid opposite knee
    assert tuple(view[23, 41]) == (255, 255, 255)  # Trunk vertical
    assert tuple(view[70, 51]) == (79, 232, 170)  # Foot-relative baseline
    assert tuple(view[43, 48]) == (79, 232, 170)  # Arrow toward the hip
    assert tuple(view[30, 59]) == (79, 232, 170)  # Optional pelvis markers
    no_baseline = annotated_reference(photo, sample)
    assert tuple(no_baseline[70, 51]) == (33, 22, 11)
