"""Synchronize actual observations with the existing running and reference workflows."""
from datetime import timedelta
from hashlib import sha256

import cv2
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from .heart_rate_capture import read_capture
from .heart_rate_playback import playback
from .heart_rate_store import list_recordings, list_syncs, load_recording, load_sync, save_sync
from .heart_rate_sync import parse_start, summarize, synchronize
from .reference_analysis import ReferenceSettings
from .reference_pipeline import evaluate_running
from .reference_store import list_baselines, list_comparisons, load_comparison, load_comparison_summary
from .running_heart_rate_video import analyze_running_video, from_reference_comparison
from .video_processor import inspect_video

METRICS = {'trunk_angle_deg': '体幹前傾角 (°)', 'hip_displacement_percent': '基準との差：足部に対する腰の相対位置 (%)',
           'hip_relative_position': '足部に対する腰の相対位置 (脚長比)', 'pelvic_obliquity_deg': '骨盤の左右傾斜 (2D, °)',
           'cadence_spm': 'ピッチ (歩/分)'}
_ERRORS = (OSError, ValueError, OverflowError, RuntimeError, cv2.error)


def synced_figure(frames, metric, *, include_hr=True, mock=False):
    fig = make_subplots(specs=[[{'secondary_y': True}]])
    x = [r['video_timestamp_ms'] / 1000 for r in frames]
    if metric:
        fig.add_trace(go.Scattergl(x=x, y=[r.get(metric) for r in frames], name=METRICS[metric],
                                   mode='lines', connectgaps=False), secondary_y=False)
        fig.update_yaxes(title_text=METRICS[metric], secondary_y=False)
    if include_hr:
        title = '対応心拍（モック）' if mock else '対応心拍'
        fig.add_trace(go.Scattergl(x=x, y=[r.get('heart_rate_bpm') for r in frames], name=title,
                                   mode='markers', marker=dict(size=4), connectgaps=False), secondary_y=bool(metric))
        fig.update_yaxes(title_text=f'{title} (bpm)', secondary_y=bool(metric))
    fig.update_layout(height=385, xaxis_title='動画・取得時刻 (秒)', margin=dict(t=36, b=56, r=35),
                      title_text='モックプレビュー：研究集計対象外' if mock else None)
    return fig


def _same_segment(samples, start, end, hr_anchor, use_elapsed, *, exclusive_end=False):
    """Use original HR observations once, not an FPS-weighted repeat per matched frame."""
    observed = []
    for sample in samples:
        timestamp = (hr_anchor + timedelta(seconds=sample['elapsed_seconds']) if use_elapsed
                     else parse_start(sample['timestamp_utc']))
        if start <= timestamp and (timestamp < end or (timestamp == end and not exclusive_end)):
            observed.append(dict(sample, elapsed_seconds=(timestamp - start).total_seconds()))
    return observed


def _save(root, session, record, metadata, frames, points, video_utc, hr_utc, use_elapsed, offset, tolerance, speed):
    if not frames:
        raise ValueError('対象区間にフレームがありません。')
    meta = record['metadata']
    mock = meta['source_type'] == 'mock'
    gaps = record['gaps']
    # CSV times retain their original UTC unless an explicit correction is enabled.
    aligned = synchronize(frames, record['samples'], video_start_utc=video_utc,
                          heart_rate_start_utc=hr_utc if use_elapsed else None, manual_offset_ms=offset,
                          tolerance_ms=tolerance, gaps=gaps, include_mock=mock)
    for row in aligned:
        row['heart_rate_time_difference_ms'] = row.pop('heart_rate_time_diff_ms')
        row['baseline_id'] = metadata.get('baseline_id')
        row['video_id'] = metadata['video_id']
    bounds = metadata.get('selected_interval_s')
    if bounds is not None:
        origin = video_utc + timedelta(milliseconds=offset)
        first, last = (origin + timedelta(seconds=s) for s in bounds)
    else:
        first, last = (parse_start(aligned[i]['aligned_timestamp_utc']) for i in (0, -1))
    observed = _same_segment(record['samples'], first, last, hr_utc, use_elapsed, exclusive_end=bounds is not None)
    combined = summarize(frames, record['samples'], duration_seconds=meta.get('duration_seconds'),
                         expected_interval_seconds=meta.get('expected_interval_seconds'))
    stats = summarize([], observed, duration_seconds=(last-first).total_seconds())
    combined.update(interval_hr_mean_bpm=stats['hr_mean_bpm'], interval_hr_sample_count=stats['heart_rate_sample_count'],
                    hr_frame_match_rate=sum(row['heart_rate_bpm'] is not None for row in aligned)/len(aligned),
                    treadmill_speed_kmh=speed, sync_offset_ms=offset, baseline_id=metadata.get('baseline_id'),
                    video_id=metadata['video_id'])
    if mock:
        combined = {key: None if 'hr' in key.split('_') or key.startswith('heart_rate_') else value
                    for key, value in combined.items()}
    detail = metadata | dict(video_recording_start_time=video_utc.isoformat(),
                             heart_rate_recording_start_time=meta['heart_rate_recording_start_time'],
                             effective_heart_rate_start=hr_utc.isoformat() if use_elapsed else None,
                             heart_rate_timestamp_basis='start + monotonic elapsed' if use_elapsed and meta['source_type'] != 'csv'
                             else ('adjusted start + CSV elapsed' if use_elapsed else 'original UTC'),
                             sync_offset_ms=offset, tolerance_ms=tolerance, treadmill_speed_kmh=speed,
                             mock_preview=mock, heart_rate_gaps=gaps, aligned_interval_utc=[first.isoformat(), last.isoformat()],
                             aligned_interval_end_exclusive=bounds is not None)
    metric = next((k for k in METRICS if any(r.get(k) is not None for r in frames)), None)
    fig = synced_figure(aligned, metric, mock=mock)
    return save_sync(root, session['session_id'], meta['recording_id'], metadata=detail, frames=aligned, summary=combined,
                     landmarks=points, graph_html=fig.to_html(full_html=True, include_plotlyjs=True))


def _baseline(root, session):
    choices = {b['baseline_id']: b for b in list_baselines(root, session['participant_id'])}
    selected = st.selectbox('立位基準（同じ匿名ID）', [None, *choices], key=f"hr_baseline_{session['session_id']}",
                            format_func=lambda k: '基準なし' if k is None else f"{choices[k].get('name') or '基準姿勢'} · {k}")
    return choices.get(selected)


def _video_options(upload, baseline, stage, key):
    cache = st.session_state.get('hr_clip_probe')
    if cache and cache[0] == upload.file_id:
        info = cache[1]
    else:
        with stage({'hr': upload}) as files:
            info = inspect_video(files['hr'])
        st.session_state['hr_clip_probe'] = upload.file_id, info
    st.caption(f'{info.width}×{info.height} px · {info.fps:g} FPS（公称） · 約 {info.duration_s:.3f} 秒')
    interval = st.slider('解析区間 (秒)', 0., info.duration_s, (0., min(30., info.duration_s)),
                         step=min(.01, info.duration_s/10), format='%.3f', key=f'{key}_interval')
    view = st.radio('撮影方向', ['side'] if baseline else ['side', 'rear'], horizontal=True,
                    format_func={'side': '真横', 'rear': '真後ろ'}.__getitem__, key=f'{key}_view')
    side, facing = 'left', 'right'
    if view == 'side':
        facing = st.radio('入力動画で身体が向く方向', ('right', 'left'), horizontal=True,
                          format_func={'right': '画面右', 'left': '画面左'}.__getitem__, key=f'{key}_facing')
        if baseline:
            side = baseline['settings']['side']
            st.caption(f"解剖学的な身体側は立位基準の{'左' if side == 'left' else '右'}側に固定します。")
        else:
            side = st.radio('カメラに近い解剖学的な側', ('left', 'right'), horizontal=True,
                            format_func={'left': '被験者の左側', 'right': '被験者の右側'}.__getitem__, key=f'{key}_side')
    full = st.checkbox('選択した方向から全身を撮影した（側面では選択した身体側が手前）', key=f'{key}_full')
    level = st.checkbox('カメラの水平を確認した', key=f'{key}_level')
    same = st.checkbox('立位基準と概ね同じ撮影位置・画角', key=f'{key}_same') if baseline else False
    return interval, view, ReferenceSettings(facing, side, confidence=baseline['settings']['confidence'] if baseline else .5,
                                             full_body_confirmed=full, level_confirmed=level, comparable_setup_confirmed=same)


def _show(root, session, rec_path, key, current=None, preview=None):
    paths = list_syncs(root, session['session_id'], rec_path.name)
    if not paths:
        return
    st.markdown('#### 保存済み同期結果')
    chosen = st.selectbox('再表示する同期', paths, index=paths.index(current) if current in paths else 0,
                          format_func=lambda p: p.name, key=f'{key}_saved_{paths[0].name}')
    result = load_sync(root, session['session_id'], rec_path.name, chosen.name)
    meta, summary, rows = result['metadata'], result['summary'], result['frames']
    if meta.get('mock_preview'):
        st.warning('モックプレビュー：心拍の研究用統計には含めません。')
    for warning in meta.get('warnings', []):
        st.warning(warning)
    cols = st.columns(4)
    for col, label, field in zip(cols, ('記録平均 (BPM)', '記録最大 (BPM)', '記録末尾60秒 (BPM)', '解析区間の平均 (BPM)'),
                                 ('hr_mean_bpm', 'hr_max_bpm', 'hr_last60s_mean_bpm', 'interval_hr_mean_bpm')):
        value = summary.get(field)
        col.metric(label, '—' if value is None else f'{value:.1f}')
    labels = dict(heart_rate_sample_count='記録全体の有効観測数', interval_hr_sample_count='動画区間の有効観測数',
                  heart_rate_coverage='記録全体の受信率（想定周期の時間枠）', hr_frame_match_rate='動画フレームへの対応率',
                  trunk_angle_mean_deg='体幹前傾角：平均 (°)', trunk_angle_stddev_deg='体幹前傾角：標準偏差 (°)',
                  hip_relative_position_mean='腰の相対位置：平均 (脚長比)',
                  hip_displacement_mean_percent='腰の相対位置の基準との差：平均 (%)',
                  hip_displacement_stddev_percent='腰の相対位置の基準との差：標準偏差 (%)',
                  pelvic_obliquity_mean_deg='骨盤左右傾斜：平均 (°)', pelvic_obliquity_stddev_deg='骨盤左右傾斜：標準偏差 (°)')
    table = [{'項目': text, '値': (f'{val:.1%}' if label.endswith(('_rate', '_coverage')) else f'{val:.4g}') if val is not None else '—'}
             for label, text in labels.items() if (val := summary.get(label)) is not None or label in ('heart_rate_coverage', 'hr_frame_match_rate')]
    st.dataframe(pd.DataFrame(table), hide_index=True)
    if baseline := meta.get('baseline_metrics'):
        st.write(f"立位基準：{meta['baseline_id']}")
        def item(label, ref, current_value):
            return {'指標': label, '立位基準': ref, '走行平均': current_value,
                    '差 (走行−立位)': None if ref is None or current_value is None else current_value-ref}
        st.dataframe([item('腰の相対位置（脚長比）', baseline.get('hip_relative_position'), summary.get('hip_relative_position_mean')),
                      item('体幹前傾角（°）', baseline.get('trunk_angle_deg'), summary.get('trunk_angle_mean_deg'))], hide_index=True)
        st.caption('走行動作に伴う姿勢差を含みます。良否判定・骨盤前傾角の推定は行いません。')
    allowed = [k for k in METRICS if any(r.get(k) is not None for r in rows)]
    options = [('―', True), *((k, h) for k in allowed for h in (False, True))]
    metric, hr = st.selectbox('表示するグラフ', options, index=2 if allowed else 0,
                             format_func=lambda t: '心拍のみ' if t[0] == '―' else METRICS[t[0]] + (' ＋ 心拍' if t[1] else ''),
                             key=f'{key}_graph_{chosen.name}')
    st.plotly_chart(synced_figure(rows, None if metric == '―' else metric, include_hr=hr, mock=meta.get('mock_preview')),
                     key=f'{key}_synced_plot')
    st.caption('同じ心拍観測が複数フレームに対応することがあります。研究集計は元の観測を1件ずつ使用します。即時反応や因果関係は仮定しません。')
    if not meta.get('source_desktop_session_id'):
        upload = preview
        if upload is None:
            upload = st.file_uploader('再生する元動画を指定（保存しません）', ['mp4', 'mov'], key=f'{key}_play_{chosen.name}')
        if upload is not None:
            digest = st.session_state.get('hr_playback_hash')
            if not digest or digest[0] != upload.file_id:
                with upload.getbuffer() as data:
                    digest = (upload.file_id, sha256(data).hexdigest())
                st.session_state['hr_playback_hash'] = digest
            if digest[1] == meta['video_id']:
                playback(upload, rows, f'{key}_{chosen.name}')
            else:
                st.caption('この同期結果と同じ動画を指定すると、再生と心拍を対応表示できます。')
    with st.expander('CSV・グラフの保存'):
        for path in (rec_path / 'heart_rate_raw.csv', *(chosen / name for name in
                     ('synchronized_metrics.csv', 'session_summary.csv', 'pose_landmarks.csv', 'synchronization.json', 'graph.html'))):
            if path.is_file():
                mime = {'.json': 'application/json', '.csv': 'text/csv', '.html': 'text/html'}[path.suffix]
                st.download_button(path.name, path.read_bytes(), path.name, mime, key=f'{key}_{path.name}', on_click='ignore')


def running_heart_rate_page(root, session, model, stage):
    st.subheader('ランニングと心拍の同期')
    if not session:
        st.info('「プロジェクト管理」で匿名セッションを作成してください。')
        return
    sid = session['session_id']
    paths = list_recordings(root, sid)
    if not paths:
        st.info('「心拍モニター」で同じセッションの心拍を先に保存してください。')
        return
    rec_path = st.selectbox('使用する心拍記録（このセッション）', paths, format_func=lambda p: p.name, key=f'hr_sync_record_{sid}')
    record = load_recording(root, sid, rec_path.name)
    meta = record['metadata']
    key = f'hr_sync_{sid}_{rec_path.name}'
    st.caption(f"心拍ソース：{meta['source_type']} · 元の記録開始 {meta['heart_rate_recording_start_time']}")
    mode = st.radio('フォームデータ', ('動画を新規解析', '保存済みの立位基準との動画比較', 'PCで直接撮影した記録'),
                    horizontal=True, key=f'{key}_mode')
    baseline = _baseline(root, session) if mode != 'PCで直接撮影した記録' else None
    source = preview = options = desktop = None
    automatic = None
    if mode == '動画を新規解析':
        preview = st.file_uploader('同期する走行動画 (MP4 / MOV)', ['mp4', 'mov'], key=f'{key}_upload')
        if preview is not None:
            try:
                options = _video_options(preview, baseline, stage, f'{key}_{preview.file_id}_{baseline["baseline_id"] if baseline else "none"}')
            except _ERRORS as error:
                st.error(f'動画の確認に失敗しました: {error}')
                preview = None
        source = preview if options is not None else None
    elif mode == '保存済みの立位基準との動画比較':
        if baseline:
            refs = [p for p in list_comparisons(root, sid, baseline['baseline_id'])
                    if load_comparison_summary(p)[0] == 'running_video']
            if refs:
                source = st.selectbox('保存済みの走行動画比較', refs, format_func=lambda p: p.name, key=f'{key}_reference_{baseline["baseline_id"]}')
        if source is None:
            st.info('このセッションに保存された立位基準と走行動画の比較を選んでください。')
    else:
        j = st.file_uploader('デスクトップの metadata.json', ['json'], max_upload_size=2, key=f'{key}_desktop_json')
        c = st.file_uploader('同じデスクトップ記録の metrics.csv', ['csv'], max_upload_size=24, key=f'{key}_desktop_csv')
        if j is not None and c is not None:
            rear = st.checkbox('front モードの記録だが、カメラは被験者の真後ろに設置した', key=f'{key}_{j.file_id}_rear')
            try:
                desktop = read_capture(j.getvalue(), c.getvalue(), session['participant_id'], is_rear=rear)
                source = desktop[0]['video_id']
                automatic = desktop[2]
            except _ERRORS as error:
                st.error(f'撮影記録を読み込めません: {error}')
    new_path = None
    if source is not None:
        source_id = source if isinstance(source, str) else getattr(source, 'file_id', source.name)
        source_key = f'{key}_{source_id}'
        if automatic:
            st.caption(f'PC撮影の最初の記録フレーム：{automatic}（取得完了時刻）')
        else:
            st.caption('動画の先頭フレームの撮影時刻を入力してください。選択区間の開始時刻ではありません。ファイルの作成日時は使用しません。')
        start = st.text_input('動画先頭の撮影開始時刻 (UTCオフセット付き)', value=automatic or '',
                              placeholder='2026-12-02T18:00:00.125+09:00', key=f'{source_key}_start')
        use_elapsed = st.checkbox('心拍の開始時刻 + 経過秒で対応付ける（元の受信UTCは保持）',
                                  value=meta['source_type'] != 'csv', key=f'{source_key}_elapsed')
        hr_start = (st.text_input('同期に使用する心拍開始時刻 (UTCオフセット付き)', value=meta['heart_rate_recording_start_time'],
                                  key=f'{source_key}_hr_start') if use_elapsed else meta['heart_rate_recording_start_time'])
        left, right, middle = st.columns(3)
        offset = left.number_input('手動オフセット (ms)', value=0, step=50, min_value=-3_600_000, max_value=3_600_000, key=f'{source_key}_offset',
                                   help='正値は動画の時刻を後ろへずらし、より遅い心拍時刻に対応させます。')
        tolerance = right.number_input('許容時間差 (ms)', value=1200, step=50, min_value=0, max_value=30_000, key=f'{source_key}_tol')
        speed = middle.number_input('速度 (km/h・任意)', min_value=0., max_value=100., step=.1,
                                    value=meta.get('treadmill_speed_kmh'), key=f'{source_key}_speed')
        if st.button('フォームと心拍を同期して保存', type='primary', disabled=not start.strip() or not hr_start.strip(), key=f'{source_key}_save'):
            progress = st.progress(0., text='姿勢を解析して同期中…')
            update = lambda x: progress.progress(float(x), text='姿勢を解析して同期中…')
            try:
                video_utc, hr_utc = parse_start(start), parse_start(hr_start)
                if desktop is not None:
                    metadata, frames, _ = desktop
                    points = []
                    if video_utc != parse_start(automatic):
                        metadata['video_start_basis'] = 'manual correction to PC capture event'
                elif options is None:
                    saved = load_comparison(source)
                    metadata, frames = from_reference_comparison(saved)
                    points = saved['landmarks']
                    metadata['reference_comparison_id'] = source.name
                else:
                    interval, view, settings = options
                    with stage({'hr': preview}) as files:
                        if baseline:
                            report, _, metrics, points = evaluate_running(baseline, files['hr'], settings, interval, model, update)
                            metadata, frames = from_reference_comparison(dict(metadata=report, frames=metrics))
                        else:
                            metadata, frames, points = analyze_running_video(files['hr'], settings, interval, model, view=view, progress=update)
                metadata.setdefault('video_start_basis', 'user-specified first source frame UTC')
                if baseline:
                    metadata.update(baseline_id=baseline['baseline_id'], baseline_metrics={key: baseline['aggregate'].get(key)
                                    for key in ('hip_relative_position', 'trunk_angle_deg')})
                new_path = _save(root, session, record, metadata, frames, points, video_utc, hr_utc, use_elapsed,
                                 offset, tolerance, speed)
                st.success('同じセッションに同期結果を保存しました。')
            except _ERRORS as error:
                st.error(f'同期できません: {error}')
            finally:
                progress.empty()
    _show(root, session, rec_path, key, current=new_path, preview=preview)
