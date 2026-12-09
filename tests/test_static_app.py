"""Integration of Streamlit widgets, local persistence and the Phase 1 pipeline."""
import csv
from pathlib import Path

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import app
from pose_estimator import Landmark
from src import analysis_pipeline
from src.data_export import list_analyses, list_sessions, load_analysis


@pytest.fixture
def clip(tmp_path):
    path = tmp_path / 'fixture.mp4'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 12, (64, 48))
    if not writer.isOpened():
        writer.release()
        pytest.skip('OpenCV MP4 encoder unavailable')
    try:
        for i in range(12):
            writer.write(np.full((48, 64, 3), i * 12, dtype=np.uint8))
    finally:
        writer.release()
    return path


class SyntheticPose:
    def __init__(self, *args, export_world=False):
        self.last_error = None
        self.last_world_landmarks = None
        self.export_world = export_world

    def estimate(self, image, timestamp_ms):
        offset = 0.03 if 400 <= timestamp_ms < 700 else -0.02 if timestamp_ms >= 700 else 0.
        points = [Landmark(0.5, 0.5, 0., .99, .99) for _ in range(33)]
        for i, x, y in [(11, 0.5 + offset * 2, 0.2), (23, 0.5 + offset, 0.5), (25, 0.5, 0.7),
                        (27, 0.5, 0.9), (29, 0.45, 0.9), (31, 0.55, 0.9)]:
            points[i] = Landmark(x, y, 0., .99, .99)
        if self.export_world:
            self.last_world_landmarks = points
        return points

    def close(self):
        pass


@pytest.mark.parametrize('separate', [False, True], ids=['single-clip', 'three-clips'])
def test_create_measure_and_reload(separate, tmp_path, clip, monkeypatch):
    output = tmp_path / 'out'
    monkeypatch.setattr(app, 'OUTPUT', output)
    monkeypatch.setattr(analysis_pipeline, 'PoseEstimator', SyntheticPose)
    model = tmp_path / 'fake.task'
    model.write_bytes(b'test model')
    monkeypatch.setattr(app, 'DEFAULT_MODEL', model)
    at = AppTest.from_string('import app; app.main()', default_timeout=20).run()
    assert not at.exception
    assert not at.file_uploader  # No measurement until a session exists.
    at.text_input[0].set_value('TEST01')
    at.button[0].click().run()
    assert not at.exception
    assert at.button[-1].proto.disabled
    if not separate:
        widget = at.radio[0]
        widget.set_value(widget.options[1]).run()
    for uploader in at.file_uploader:
        uploader.set_value((clip.name, clip.read_bytes(), 'video/mp4'))
    at.run()
    assert not at.exception
    assert at.button[-1].proto.disabled
    at.radio[1].set_value('right')
    at.radio[2].set_value('left')
    if separate:
        at.run()
        assert at.button[-1].proto.disabled
        next(w for w in at.checkbox if '3本とも' in w.label).check()
    next(w for w in at.checkbox if 'PNG' in w.label).check()
    next(w for w in at.checkbox if 'world' in w.label).check()
    at.run()
    assert len(at.slider) >= 6  # Three timeline controls and quality settings.
    next(b for b in at.button if b.label == 'フレームを表示').click().run()
    assert not at.error and len(at.image) == 1
    next(b for b in at.button if b.label == 'N・A・Pを解析して保存').click().run()
    assert not at.exception
    assert not at.error
    assert any('保存しました' in message.value for message in at.success)
    session, = list_sessions(output)
    run, = list_analyses(output, session['session_id'])
    data = load_analysis(run)
    assert len(data['metadata']['sources']) == (3 if separate else 1)
    assert set(data['images']) == {'N', 'A', 'P'}
    assert all(s['pelvic_angle_deg'] is None and s['valid_frame_count'] > 0 for s in data['summary'])
    summary = {row['posture']: row for row in data['summary']}
    assert summary['N']['hip_displacement_percent'] == 0
    if not separate:
        assert summary['A']['hip_displacement_percent'] > 0 > summary['P']['hip_displacement_percent']
    with (run / 'landmarks.csv').open(encoding='utf-8-sig', newline='') as source:
        landmarks = list(csv.DictReader(source))
    assert len(landmarks) == len(data['frames']) * 33
    assert landmarks[0]['world_x'] == '0.5'
    assert not list(Path(output).rglob('*.mp4'))
    clean_browser = AppTest.from_string('import app; app.main()').run()
    assert not clean_browser.exception
    assert len(clean_browser.get('plotly_chart')) == 2
    assert len(clean_browser.image) == 3
