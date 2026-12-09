import csv
import json
from datetime import datetime, timezone
from time import monotonic_ns, sleep

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import app
from pose_estimator import Landmark
from src import heart_rate_monitor, running_heart_rate_video
from src.data_export import create_session
from src.heart_rate_ble import HeartRateEvent, HeartRateSample
from src.heart_rate_capture import read_capture
from src.heart_rate_session import HeartRateSessionService, MockHeartRateSource
from src.heart_rate_store import list_recordings, list_syncs, load_recording, load_sync, save_recording

START = '2026-12-02T00:00:00+00:00'


class _FakeWorker:
    def __init__(self, queue):
        self.queue = queue
        self.status = 'receiving'

    def snapshot(self):
        return dict(status=self.status, detail='', devices=[])

    def connect(self, device, *, pair=False):
        pass

    def disconnect(self):
        self.status = 'stopped'

    def close(self):
        pass


def test_worker_queue_recording_gaps_and_immutable_session(tmp_path):
    session = create_session(tmp_path, 'P1', '2026-12-02', '')
    other = create_session(tmp_path, 'P1', '2026-12-02', '')
    service = HeartRateSessionService(_FakeWorker)
    try:
        q = service.worker.queue
        q.put(HeartRateSample(START, monotonic_ns(), 130, 'device'))
        assert service.view()['current'] == 130
        service.start(session, treadmill_speed_kmh=10, expected_interval_seconds=1)
        t = monotonic_ns()
        q.put(HeartRateSample(START, t, 131, 'device'))
        q.put(HeartRateEvent('stopped', START, t + 1000))
        q.put(HeartRateSample(START, t + 3000, 149, 'other'))
        q.put(HeartRateSample(START, t + 8000, 141, 'device'))
        with pytest.raises(ValueError):
            service.disconnect(other['session_id'])
        with pytest.raises(ValueError):
            service.stop(other['session_id'])
        assert service.view()['recording'] == session['session_id']
        service.stop(session['session_id'])
        with pytest.raises(ValueError):
            service.save(tmp_path, other['session_id'], save_recording)
        chosen = service.save(tmp_path, session['session_id'], save_recording)
        record = load_recording(tmp_path, session['session_id'], chosen.name)
        assert [row['heart_rate_bpm'] for row in record['samples']] == [131, 141]
        gap, = record['gaps']
        assert gap['end_elapsed_seconds'] == record['samples'][-1]['elapsed_seconds']
        assert gap['start_elapsed_seconds'] > record['samples'][0]['elapsed_seconds']
        now = monotonic_ns()
        q.put(HeartRateSample(START, now - 6 * 10**9, 199, 'device'))
        assert service.view()['current'] is None
        assert MockHeartRateSource.sample(2, START, now) == MockHeartRateSource.sample(2, START, now)
    finally:
        service.close()


def test_new_connection_ignores_previous_device_samples():
    service = HeartRateSessionService(_FakeWorker)
    try:
        q = service.worker.queue
        q.put(HeartRateSample(START, monotonic_ns(), 100, 'old'))
        assert service.view()['current'] == 100
        service.connect('new')
        q.put(HeartRateSample(START, monotonic_ns(), 110, 'old'))
        assert service.view()['current'] is None
        q.put(HeartRateEvent('connected', START, monotonic_ns()))
        q.put(HeartRateSample(START, monotonic_ns(), 115, 'old'))
        assert service.view()['current'] is None
        q.put(HeartRateSample(START, monotonic_ns(), 120, 'new'))
        assert service.view()['current'] == 120
    finally:
        service.close()


def test_desktop_capture_anchor_and_owner():
    wall = int(datetime.fromisoformat(START).timestamp()) * 10**9
    meta = dict(participant_id='P1', session_id='run', view_mode='front',
                configuration={'timestamp_domain': 'host_monotonic_acquisition_ms'},
                clock_anchor={'unix_time_ns': wall, 'host_monotonic_ms': 3000.}, first_frame_source_timestamp_ms=3500.)
    metrics = (b'participant_id,session_id,view_mode,timestamp_ms,sample_index,pelvic_obliquity_abs_deg\n'
               b'P1,run,front,0,0,2\nP1,run,front,156.25,1,NaN\n')
    data = json.dumps(meta).encode()
    provenance, frames, start = read_capture(data, metrics, 'P1', is_rear=True)
    assert start == datetime(2026, 12, 2, 0, 0, 0, 500000, tzinfo=timezone.utc).isoformat()
    assert provenance['view'] == 'rear' and frames[0]['pelvic_obliquity_deg'] == 2
    assert frames[1]['video_timestamp_ms'] == 156.25 and frames[1]['pelvic_obliquity_deg'] is None
    with pytest.raises(ValueError):
        read_capture(data, metrics, 'P2')


class _Pose:
    def __init__(self, *_, **_options):
        self.last_error = None

    def estimate(self, _image, _timestamp):
        points = [Landmark(.5, .5, 0, .95, .96)] * 33
        for i, x, y in [(11, .59, .19), (23, .54, .47), (25, .50, .66),
                        (27, .50, .85), (29, .46, .88), (31, .54, .88)]:
            points[i] = Landmark(x, y, 0, .95, .96)
        return points

    def close(self):
        pass


def _widget(items, label):
    return next(item for item in items if item.label == label)


def _assert_clear(at):
    assert not at.exception, [error.message for error in at.exception]
    assert not at.error, [error.value for error in at.error]


def test_ui_csv_sync_and_reload(monkeypatch, tmp_path):
    monkeypatch.setenv('PELVI_ENABLE_LEGACY_HR', '1')
    output = tmp_path / 'output'
    monkeypatch.setattr(app, 'OUTPUT', output)
    model = tmp_path / 'fake.task'
    model.write_bytes(b'pose fixture')
    monkeypatch.setattr(app, 'DEFAULT_MODEL', model)
    monkeypatch.setattr(running_heart_rate_video, 'PoseEstimator', _Pose)
    session = create_session(output, 'P100', '2026-12-02', 'fixture')
    sid = session['session_id']
    at = AppTest.from_string('import app; app.main()', default_timeout=30)
    at.session_state['workspace_tab'] = '心拍モニター'
    at.session_state['hr_monitor_mode'] = 'CSVインポート'
    at.run()
    _widget(at.file_uploader, '心拍 CSV').set_value(('pulse.csv', b't,p\n0,130\n500,150\n550,170\n600,190\n', 'text/csv')).run()
    _widget(at.radio, '時刻の形式').set_value('milliseconds').run()
    _widget(at.text_input, '心拍時間軸の開始時刻（相対時刻の場合は必須）').set_value(START)
    _widget(at.button, '心拍CSVを確認してセッションに保存').click().run()
    _assert_clear(at)
    rec, = list_recordings(output, sid)
    raw_before = (rec / 'heart_rate_raw.csv').read_bytes()
    movie = tmp_path / 'fixture.mp4'
    writer = cv2.VideoWriter(str(movie), cv2.VideoWriter_fourcc(*'mp4v'), 10, (160, 120))
    if not writer.isOpened():
        writer.release()
        pytest.skip('OpenCV MP4 encoder unavailable')
    for _ in range(6):
        writer.write(np.zeros((120, 160, 3), np.uint8))
    writer.release()
    at.session_state['workspace_tab'] = 'ランニングと心拍の同期'
    at.run()
    _widget(at.file_uploader, '同期する走行動画 (MP4 / MOV)').set_value((movie.name, movie.read_bytes(), 'video/mp4')).run()
    _widget(at.text_input, '動画先頭の撮影開始時刻 (UTCオフセット付き)').set_value(START)
    _widget(at.number_input, '許容時間差 (ms)').set_value(100).run()
    _widget(at.button, 'フォームと心拍を同期して保存').click().run()
    _assert_clear(at)
    synced, = list_syncs(output, sid, rec.name)
    result = load_sync(output, sid, rec.name, synced.name)
    assert [r['heart_rate_bpm'] for r in result['frames']] == [130, 130, None, None, 150, 150]
    assert result['summary']['interval_hr_mean_bpm'] == 150 and result['summary']['interval_hr_sample_count'] == 3
    assert result['summary']['hr_frame_match_rate'] == pytest.approx(2/3)
    assert result['frames'][0]['trunk_angle_deg'] is not None
    assert result['frames'][0]['pelvic_obliquity_deg'] is None
    assert len(at.get('plotly_chart')) == 1 and len(at.get('download_button')) == 6
    assert (rec / 'heart_rate_raw.csv').read_bytes() == raw_before
    assert not list(output.rglob('*.mp4'))
    with (synced / 'synchronized_metrics.csv').open(encoding='utf-8-sig', newline='') as fh:
        rows = list(csv.DictReader(fh))
        assert rows[2]['heart_rate_bpm'] == '' and rows[0]['heart_rate_time_difference_ms'] == '0.0'
    fresh = AppTest.from_string('import app; app.main()', default_timeout=30)
    fresh.session_state['workspace_tab'] = 'ランニングと心拍の同期'
    fresh.run()
    _assert_clear(fresh)
    assert len(fresh.get('download_button')) == 6


def test_mock_live_ui_reruns_do_not_duplicate_recording(monkeypatch, tmp_path):
    monkeypatch.setenv('PELVI_ENABLE_LEGACY_HR', '1')
    monkeypatch.setattr(app, 'OUTPUT', tmp_path)
    session = create_session(tmp_path, 'P1', '2026-12-02', '')
    service = HeartRateSessionService(_FakeWorker)
    monkeypatch.setattr(heart_rate_monitor, 'get_service', lambda: service)
    try:
        at = AppTest.from_string('import app; app.main()', default_timeout=20)
        at.session_state['workspace_tab'] = '心拍モニター'
        at.run()
        _widget(at.radio, 'ライブのデータソース').set_value('mock').run()
        _widget(at.button, 'モックの受信を開始').click().run()
        for _ in range(25):
            if service.view()['current'] is not None:
                break
            sleep(.05)
        at.run()
        _widget(at.button, '心拍記録開始').click().run()
        assert service.view()['recording'] == session['session_id']
        service._queue.put(MockHeartRateSource.sample(8, START, monotonic_ns()))
        at.run().run()
        _widget(at.button, '記録停止').click().run()
        _widget(at.button, '心拍記録をセッションに保存').click().run()
        _assert_clear(at)
        path, = list_recordings(tmp_path, session['session_id'])
        record = load_recording(tmp_path, session['session_id'], path.name)
        assert record['metadata']['source_type'] == 'mock'
        assert sum(row['timestamp_utc'] == START for row in record['samples']) == 1
    finally:
        service.close()
