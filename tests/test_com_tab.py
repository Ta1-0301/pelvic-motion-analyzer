"""Standard Streamlit entry point and complete no-BLE QA (synthetic pose fixture)."""
import csv
import json

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import app
from src import com_tab
from src.com_export import FILES, list_com_runs
from src.data_export import create_session
from test_com_analysis import poses


def by_label(widgets, label):
    return next(w for w in widgets if w.label == label)


def test_three_video_workflow_without_heart_rate(monkeypatch, tmp_path):
    monkeypatch.delenv('PELVI_ENABLE_LEGACY_HR', raising=False)
    output = tmp_path / 'output'
    monkeypatch.setattr(app, 'OUTPUT', output)
    session = create_session(output, 'COM-QA', '2026-12-09', '')
    movie = tmp_path / 'geometry_fixture.mp4'
    writer = cv2.VideoWriter(str(movie), cv2.VideoWriter_fourcc(*'mp4v'), 30, (320, 240))
    if not writer.isOpened():
        writer.release()
        pytest.skip('OpenCV MP4 encoder unavailable')
    for i in range(101):
        writer.write(np.full((240, 320, 3), i, np.uint8))
    writer.release()
    fixture = poses(frames=101)
    calls = []

    class SyntheticPose:
        def __init__(self, _model):
            self.index = 0
            calls.append(self)

        def estimate(self, image, timestamp_ms):
            lm = fixture[self.index].landmarks
            self.index += 1
            assert image.shape == (240, 320, 3) and timestamp_ms >= 0
            return lm

        def close(self):
            self.closed = True

    monkeypatch.setattr(com_tab, 'PoseEstimator', SyntheticPose)
    model = tmp_path / 'fixture.task'
    model.write_bytes(b'synthetic pose stub')
    monkeypatch.setattr(app, 'DEFAULT_MODEL', model)
    at = AppTest.from_string('import app; app.main()', default_timeout=40)
    at.session_state['workspace_tab'] = '重心動態解析'
    at.run()
    assert not at.exception and not {'心拍モニター', 'ランニングと心拍の同期'} & {tab.label for tab in at.tabs}
    tab = next(t for t in at.tabs if t.label == '重心動態解析')
    by_label(tab.number_input, '速度（km/h）').set_value(10.)
    by_label(tab.text_input, 'シューズ（比較時は必須）').set_value('fixture')
    by_label(tab.checkbox, 'N・A・Pの速度・傾斜・シューズ・撮影方向・カメラ位置・照明を統一した').check()
    body = movie.read_bytes()
    for widget, c in zip(tab.file_uploader, 'NAP'):
        widget.set_value((c+'.mp4', body, 'video/mp4'))
    at.run()
    for c in 'NAP':
        by_label(at.selectbox, f'{c} データの由来').select('synthetic')
    at.run()
    by_label(at.button, '選択された動画を解析').click().run()
    assert not at.exception and len(at.metric) == 4 and len(calls) == 3 and all(stub.closed for stub in calls)
    assert by_label(at.metric, 'COM有効フレーム率').value == '100.0%'
    assert by_label(at.metric, '推定重心上下動・周期平均').value.endswith(' px')
    assert by_label(at.metric, '位置エネルギー変化幅・周期平均').value == 'N/A'
    assert len(at.get('plotly_chart')) == 2
    at.run()
    assert len(calls) == 3
    by_label(at.button, '現在の解析をCSV・JSONとして保存').click().run()
    assert not at.exception
    record, = list_com_runs(output, session['session_id'])
    assert {f.name for f in record.iterdir()} == set(FILES)
    md = json.loads((record / 'session_metadata.json').read_text('utf-8'))
    assert set(md['trials']) == set('NAP') and all(t['source'] == 'synthetic' for t in md['trials'].values())
    with (record / 'condition_comparison.csv').open(encoding='utf-8-sig', newline='') as stream:
        row = next(csv.DictReader(stream))
    assert row['unit'] == 'px' and float(row['A_minus_N']) == 0.
    assert not list(output.rglob('*.mp4'))
