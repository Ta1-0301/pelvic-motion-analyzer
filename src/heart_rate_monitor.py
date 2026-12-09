"""Heart-rate controls within the existing Streamlit session workspace."""
from datetime import timedelta
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from .heart_rate_session import STALE_SECONDS, get_service
from .heart_rate_store import list_recordings, load_recording, save_recording
from .heart_rate_sync import csv_headers, import_samples, parse_start, summarize

STATUS = dict(idle='未接続', scanning='検索中', connecting='接続中', connected='接続済み',
              receiving='データ受信中', stopped='通信停止', error='エラー')


def heart_figure(points, *, stale_after=None, gaps=()):
    x, y = [], []
    previous = None
    gaps = iter(sorted(gaps, key=lambda g: g['start_elapsed_seconds']))
    gap = next(gaps, None)
    for elapsed, bpm in points:
        while gap and gap['end_elapsed_seconds'] <= (previous if previous is not None else -1):
            gap = next(gaps, None)
        if previous is not None and ((stale_after and elapsed - previous >= stale_after)
                or (gap and gap['start_elapsed_seconds'] < elapsed and previous < gap['end_elapsed_seconds'])):
            x.append(elapsed); y.append(None)
        x.append(elapsed); y.append(bpm)
        previous = elapsed
    fig = go.Figure(go.Scattergl(x=x, y=y, mode='markers+lines', connectgaps=False, name='心拍数'))
    fig.update_layout(height=300, margin=dict(t=14, b=45, r=20), xaxis_title='経過時間 (秒)', yaxis_title='心拍数 (bpm)')
    return fig


def _run(action, *args, **kwargs):
    try:
        return action(*args, **kwargs)
    except (OSError, ValueError, RuntimeError) as error:
        st.error(str(error))
        return None


def _speed(key):
    return st.number_input('トレッドミル速度 (km/h・任意)', min_value=0., max_value=100., value=None,
                           step=.1, key=f'{key}_speed')


def _cadence(key):
    return st.number_input('想定受信周期 (秒・任意)', min_value=.1, max_value=60., value=None,
                           step=.1, help='時計やCSVに実際の想定周期がある場合だけ指定。', key=f'{key}_period')


@st.fragment(run_every=1)
def _live_panel(root, session):
    service = get_service()
    window = st.radio('ライブグラフの表示範囲', (30, 60, 0), index=1, horizontal=True,
                      format_func=lambda v: f'直近{v}秒' if v else 'セッション全体', key='hr_live_range')
    state = service.view(window)
    recording, pending = state['recording'], state['pending']
    sid = session['session_id']
    st.write(f"接続状態：**{STATUS.get(state['status'], state['status'])}**")
    if state['detail']:
        (st.error if state['status'] == 'error' else st.info)(state['detail'])
    st.caption(f"最終受信 (UTC)：{state['last_received_utc'] or '—'}")
    source = st.radio('ライブのデータソース', ('ble', 'mock'), horizontal=True,
                      index=int(state['source'] == 'mock'), disabled=bool(recording),
                      format_func=lambda v: 'BLE実機' if v == 'ble' else 'モック（研究集計から除外）',
                      key='hr_live_source')
    if source != state['source'] and not recording:
        _run(service.select_source, source)
        state = service.view(window)
    if state['source'] == 'ble':
        st.caption('時計で心拍共有をオンにし、近くに置きます。検索できない場合は共有・Bluetooth・Windowsの権限を確認してください。')
        busy = state['status'] in {'scanning', 'connecting'}
        if st.button('BLEを検索', disabled=bool(recording or busy or state['status'] in {'connected', 'receiving'})):
            _run(service.scan)
        devices = {d['device_id']: d['name'] for d in state['devices']}
        if devices:
            chosen = st.selectbox('心拍サービスを広告するデバイス', devices.keys(),
                                  format_func=lambda k: f'{devices[k]} · {k}', key='hr_device')
            pair = st.checkbox('接続時にペアリングを要求する（必要時のみ）', key='hr_pair')
            if st.button('接続', disabled=bool(recording or busy or state['status'] in {'connected', 'receiving'})):
                _run(service.connect, chosen, pair=pair)
        if st.button('切断', disabled=state['status'] == 'idle' or bool(recording and recording != sid)):
            _run(service.disconnect, sid)
    else:
        st.warning('モック：画面と同期の動作確認用です。実測の心拍ではありません。')
        other_owns_recording = bool(recording and recording != sid)
        if st.button('モックの受信を開始', disabled=state['mock_on'] or other_owns_recording):
            _run(service.start_mock, sid)
        if st.button('モックの受信を停止', disabled=not state['mock_on'] or other_owns_recording):
            _run(service.disconnect, sid)
    st.metric('現在の心拍数', f"{state['current']:g} BPM" if state['current'] is not None else '—')
    st.caption(f'PCが受信した時刻です。{STALE_SECONDS}秒無受信なら現在値を更新せず、表示を停止します。')
    st.plotly_chart(heart_figure(state['points'], stale_after=STALE_SECONDS, gaps=state['gaps']), key='hr_live_chart')
    if recording == sid:
        st.success(f"このセッションに記録中 · {state['last_recorded_count']} 件")
        if st.button('記録停止'):
            _run(service.stop, sid)
            st.rerun(scope='app')
    elif recording or (pending and pending != sid):
        st.warning(f'別のセッションで記録中または保存待ちです。サイドバーで戻ってください：{recording or pending}')
    elif pending == sid:
        st.info(f"記録停止 · {state['pending_samples']} 件（未保存）")
        if state['pending_reason'] not in ('user_stop', None):
            st.warning('記録上限に達したため自動停止しました。必要な場合は保存してください。')
        if st.button('心拍記録をセッションに保存', type='primary'):
            path = _run(service.save, root, sid, save_recording)
            if path:
                st.session_state['hr_notice'] = ('success', '心拍記録を保存しました。')
                st.rerun(scope='app')
        if st.checkbox('未保存の記録を破棄することを確認') and st.button('未保存記録を破棄'):
            service.discard(sid)
            st.rerun(scope='app')
    else:
        speed = _speed(f'hr_live_{sid}')
        cadence = _cadence(f'hr_live_{sid}') if state['source'] == 'ble' else None
        if st.button('心拍記録開始', type='primary', disabled=state['current'] is None):
            try:
                service.start(session, treadmill_speed_kmh=speed, expected_interval_seconds=cadence)
            except (OSError, ValueError, RuntimeError) as error:
                st.error(str(error))
            else:
                st.rerun(scope='app')


def _csv_panel(root, session):
    sid = session['session_id']
    st.caption('UTF-8 CSV。実際の観測値のみを読み込みます。時刻はUTCオフセット付き日時、または秒／ミリ秒です。')
    upload = st.file_uploader('心拍 CSV', type=['csv'], max_upload_size=12, key=f'hr_csv_{sid}')
    if upload is None:
        return
    data = upload.getvalue()
    headers = _run(csv_headers, data)
    if not headers:
        return
    key = f'hr_csv_{sid}_{upload.file_id}'
    time_name = st.selectbox('時刻の列', headers, index=headers.index('timestamp') if 'timestamp' in headers else 0,
                             key=f'{key}_time')
    bpm_name = st.selectbox('BPMの列', headers,
                            index=headers.index('heart_rate_bpm') if 'heart_rate_bpm' in headers else min(1, len(headers)-1),
                            key=f'{key}_bpm')
    kind = st.radio('時刻の形式', ('utc', 'seconds', 'milliseconds'), horizontal=True,
                    format_func=dict(utc='オフセット付き日時', seconds='相対秒', milliseconds='相対ミリ秒').__getitem__,
                    key=f'{key}_kind')
    start = st.text_input('心拍時間軸の開始時刻（相対時刻の場合は必須）', placeholder='2026-12-02T18:00:00+09:00',
                          key=f'{key}_start')
    speed = _speed(key)
    cadence = _cadence(key)
    if st.button('心拍CSVを確認してセッションに保存', key=f'{key}_import'):
        rows = _run(import_samples, data, time_column=time_name, bpm_column=bpm_name, time_kind=kind,
                    start_utc=start.strip() or None)
        if rows:
            anchor = (parse_start(rows[0]['timestamp_utc']) - timedelta(seconds=rows[0]['elapsed_seconds'])).isoformat()
            metadata = dict(heart_rate_recording_start_time=anchor, source_type='csv', treadmill_speed_kmh=speed,
                            duration_seconds=rows[-1]['elapsed_seconds'], timestamp_basis=f'user CSV: {kind}',
                            expected_interval_seconds=cadence,
                            import_columns=dict(time=time_name, bpm=bpm_name))
            path = _run(save_recording, root, sid, metadata=metadata, samples=rows, gaps=[])
            if path:
                st.success(f'{len(rows)} 件の観測を保存しました。')


def _recordings(root, session):
    sid = session['session_id']
    paths = list_recordings(root, sid)
    if not paths:
        st.info('保存済みの心拍記録はありません。')
        return
    path = st.selectbox('再表示する心拍記録', paths, format_func=lambda p: p.name, key=f'hr_recording_{sid}_{paths[0].name}')
    record = load_recording(root, sid, path.name)
    meta, samples = record['metadata'], record['samples']
    st.caption(f"ソース：{meta['source_type']} · 開始：{meta['heart_rate_recording_start_time']} · 観測：{len(samples)} 件")
    if meta['source_type'] == 'mock':
        st.warning('モック記録：研究集計には含めません。')
    stats = summarize([], samples, duration_seconds=meta.get('duration_seconds'),
                      expected_interval_seconds=meta.get('expected_interval_seconds'))
    for col, key, label in zip(st.columns(3), ('hr_mean_bpm', 'hr_max_bpm', 'hr_last60s_mean_bpm'),
                               ('平均 (BPM)', '最大 (BPM)', '記録末尾60秒の平均 (BPM)')):
        value = stats.get(key)
        col.metric(label, f'{value:.1f}' if value is not None else '—')
    st.plotly_chart(heart_figure([(r['elapsed_seconds'], r['heart_rate_bpm']) for r in samples],
                                stale_after=meta.get('stale_threshold_seconds'), gaps=record['gaps']), key=f'hr_saved_plot_{sid}')
    st.caption(f"研究集計の有効観測：{stats['heart_rate_sample_count']} 件")
    rate = stats.get('heart_rate_coverage')
    st.caption(f'受信率（想定周期の時間枠に1件以上）: {rate:.1%}' if rate is not None
               else '受信率: 想定受信周期が不明、または研究集計対象外。動画フレームへの対応率とは異なります。')
    if record['gaps']:
        with st.expander('受信が途切れた区間'):
            st.dataframe(record['gaps'], hide_index=True)
    st.download_button('heart_rate_raw.csv', (Path(path) / 'heart_rate_raw.csv').read_bytes(),
                       'heart_rate_raw.csv', 'text/csv', on_click='ignore', key=f'hr_download_{sid}')


def monitor_page(root, session):
    st.subheader('心拍モニター')
    if not session:
        st.info('「プロジェクト管理」で匿名セッションを作成してください。')
        return
    st.caption('ローカルの研究記録用です。医療用の計測や、運動の安全性の判断には使えません。')
    if notice := st.session_state.pop('hr_notice', None):
        getattr(st, notice[0])(notice[1])
    mode = st.radio('取得方法', ('リアルタイム接続', 'CSVインポート'), horizontal=True, key='hr_monitor_mode')
    if mode == 'リアルタイム接続':
        _live_panel(root, session)
    else:
        _csv_panel(root, session)
    st.markdown('#### 保存済み心拍記録')
    _recordings(root, session)
