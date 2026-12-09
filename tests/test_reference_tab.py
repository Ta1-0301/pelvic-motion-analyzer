"""End-to-end application wiring with synthetic pose detections and actual file decoders."""
import csv

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import app
from pose_estimator import Landmark
from src import reference_pipeline
from src.data_export import create_session
from src.reference_store import list_baselines, list_comparisons, load_comparison


class _Pose:
    def __init__(self, *args, **kwargs):
        self.last_error = None

    def estimate(self, image, timestamp_ms=0):
        value = image.mean()
        if value < 8:
            return None
        delta = 0 if value < 70 else .04
        points = [Landmark(.5, .5, 0, .95, .96)] * 33
        for i, x, y in [(11, .5 + 2*delta, .19), (23, .5 + delta, .47), (25, .50, .66),
                        (27, .50, .85), (29, .46, .88), (31, .54, .88)]:
            points[i] = Landmark(x, y, 0, .95, .96)
        return points

    def close(self):
        pass


def _photo(v):
    ok, data = cv2.imencode('.png', np.full((120, 160, 3), v, dtype=np.uint8))
    assert ok
    return f'pose{v}.png', data.tobytes(), 'image/png'


def _mp4(path):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 12, (160, 120))
    if not writer.isOpened():
        writer.release()
        pytest.skip('OpenCV MP4 encoder unavailable')
    for color in (40, 40, 0, 80, 80):
        writer.write(np.full((120, 160, 3), color, np.uint8))
    writer.release()
    return path.name, path.read_bytes(), 'video/mp4'


def _ready(monkeypatch, tmp_path):
    output = tmp_path / 'output'
    monkeypatch.setattr(app, 'OUTPUT', output)
    model = tmp_path / 'fixture.task'
    model.write_bytes(b'mock model')
    monkeypatch.setattr(app, 'DEFAULT_MODEL', model)
    monkeypatch.setattr(reference_pipeline, 'ImagePoseEstimator', _Pose)
    monkeypatch.setattr(reference_pipeline, 'PoseEstimator', _Pose)
    session = create_session(output, 'TEST42', '2026-12-02', 'test')
    at = AppTest.from_string('import app; app.main()', default_timeout=25)
    at.session_state['workspace_tab'] = '基準姿勢との比較'
    at.run()
    assert not at.exception
    tab = next(tab for tab in at.tabs if tab.label == '基準姿勢との比較')
    return at, tab, session, output


def _widget(elements, label):
    return next(element for element in elements if element.label == label)


def _register(at, value):
    _widget(at.file_uploader, '基準写真（1〜8枚）').set_value([_photo(value)]).run()
    _widget(at.button, '基準写真を解析').click().run()
    assert not at.error and not at.exception
    _widget(at.button, '基準姿勢として保存').click().run()
    assert not at.error and not at.exception


def test_register_compare_reload_and_switch_baseline(monkeypatch, tmp_path):
    at, tab, session, output = _ready(monkeypatch, tmp_path)
    _widget(tab.radio, '操作').set_value('静止画像との比較').run()
    assert not next(t for t in at.tabs if t.label == '基準姿勢との比較').file_uploader
    assert not list_baselines(output, 'TEST42')
    _widget(at.radio, '操作').set_value('基準姿勢の登録').run()
    _register(at, 40)
    first, = list_baselines(output, 'TEST42')
    _register(at, 80)
    second, again = list_baselines(output, 'TEST42')
    assert again['baseline_id'] == first['baseline_id']
    assert first['aggregate']['hip_relative_position'] != second['aggregate']['hip_relative_position']
    _widget(at.radio, '操作').set_value('静止画像との比較').run()
    assert _widget(at.selectbox, '使用する基準姿勢（この被験者）').value == second['baseline_id']
    _widget(at.file_uploader, '比較写真').set_value(_photo(80)).run()
    _widget(at.button, '比較写真を解析して保存').click().run()
    assert not at.error and not at.exception
    path, = list_comparisons(output, session['session_id'], second['baseline_id'])
    row, = load_comparison(path)['summary']
    assert row['hip_displacement_percent'] == pytest.approx(0.)
    assert row['delta_trunk_angle'] == pytest.approx(0.) and row['delta_pelvic_angle'] is None
    assert len(at.get('plotly_chart')) == 2
    assert len(at.get('download_button')) == 4
    assert len(at.image) == 3  # representative + both compared originals
    _widget(at.selectbox, '使用する基準姿勢（この被験者）').set_value(first['baseline_id']).run()
    assert not at.exception and not at.error
    _widget(at.file_uploader, '比較写真').set_value(_photo(80)).run()
    _widget(at.button, '比較写真を解析して保存').click().run()
    assert not at.error and not at.exception
    _widget(at.checkbox, '手動ラベル N・A・P の棒グラフを表示').check().run()
    assert len(at.get('plotly_chart')) == 3
    other, = list_comparisons(output, session['session_id'], first['baseline_id'])
    row, = load_comparison(other)['summary']
    assert row['hip_displacement_percent'] > 0 and row['delta_trunk_angle'] > 0
    with (other / 'comparison_summary.csv').open(encoding='utf-8-sig', newline='') as src:
        record, = list(csv.DictReader(src))
    assert record['baseline_id'] == first['baseline_id']
    assert record['delta_pelvic_angle'] == ''
    fresh = AppTest.from_string('import app; app.main()', default_timeout=25)
    fresh.session_state['workspace_tab'] = '基準姿勢との比較'
    fresh.run()
    assert not fresh.error and not fresh.exception and len(fresh.get('download_button')) == 4

    another = create_session(output, 'TEST42', '2026-12-03', 'same participant')
    fresh.run()
    _widget(fresh.sidebar.selectbox, '対象セッション').set_value(another['session_id']).run()
    assert not fresh.error and not fresh.exception
    assert _widget(fresh.selectbox, '使用する基準姿勢（この被験者）').value == second['baseline_id']
    assert not fresh.get('download_button')  # Baselines carry over, not session comparisons.


def test_markers_video_and_no_pose(monkeypatch, tmp_path):
    at, _, session, output = _ready(monkeypatch, tmp_path)
    _widget(at.file_uploader, '基準写真（1〜8枚）').set_value([_photo(40)]).run()
    _widget(at.checkbox, '同じ身体側の実物の ASIS・PSIS マーカーを手動指定する').check().run()
    for input_, value in zip(at.number_input, [85, 55, 65, 52]):
        input_.set_value(value)
    at.run()
    _widget(at.button, '基準写真を解析').click().run()
    assert not at.error and not at.exception
    _widget(at.button, '基準姿勢として保存').click().run()
    baseline, = list_baselines(output, 'TEST42')
    assert baseline['aggregate']['pelvic_angle_deg'] > 0
    _widget(at.radio, '操作').set_value('静止画像との比較').run()
    _widget(at.file_uploader, '比較写真').set_value(_photo(0)).run()
    _widget(at.button, '比較写真を解析して保存').click().run()
    path, = list_comparisons(output, session['session_id'], baseline['baseline_id'])
    assert not at.error and not at.exception
    row, = load_comparison(path)['summary']
    assert row['hip_displacement_percent'] is row['delta_trunk_angle'] is None
    assert row['delta_pelvic_angle'] is None
    _widget(at.radio, '操作').set_value('ランニング動画との比較').run()
    _widget(at.file_uploader, '走行動画（MP4 / MOV）').set_value(_mp4(tmp_path / 'run.mp4')).run()
    _widget(at.button, '走行動画を解析して保存').click().run()
    assert not at.error and not at.exception
    assert len(at.get('plotly_chart')) == 2
    p, _ = list_comparisons(output, session['session_id'], baseline['baseline_id'])
    result = load_comparison(p)
    assert result['frames'][2]['hip_displacement_percent'] is None
    assert result['frames'][-1]['hip_displacement_percent'] > 0
    assert len(result['frames']) == 5
    assert result['image'] is None and not list(output.rglob('*.mp4'))
    _widget(at.radio, '体幹の時系列表示').set_value('delta_trunk_angle').run()
    assert not at.error and not at.exception
