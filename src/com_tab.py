"""Streamlit COM workspace; reuses session, baselines, staging and VIDEO pose extraction."""
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import SpooledTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import pandas as pd
import streamlit as st

from pose_estimator import DEFAULT_MODEL, MODEL_URL, PoseEstimator
from .anthropometric_model import MODELS
from .com_analysis import CONDITIONS, Trial, analyze_trial, trial_cycles, trial_summary
from .com_calibration_ui import calibration_picker
from .com_comparison import METRICS, compare_trials
from .com_export import FILES, list_com_runs, save_com_run
from .com_visualization import cycle_figure, overlay, trace_figure
from .data_export import _is_link
from .gait_cycle_detector import parse_boundaries
from .reference_store import list_baselines
from .video_processor import MAX_DECODED_FRAMES, MAX_DURATION_S, MAX_INFERENCE_FRAMES, fetch_frame, inspect_video, process_video
from .vertical_oscillation import FilterSettings, valid_runs

_ERRORS = (OSError, ValueError, RuntimeError, cv2.error)
_SOURCE_LABELS = {'demo_video': 'デモ／動作確認用の実動画', 'measurement_video': '研究用の実測動画',
                  'synthetic': '合成／モック（テスト用）'}
_SCOPE = '単眼2D推定です。位置エネルギーの変動幅は、エネルギー損失、筋仕事、回収効率、代謝消費量、ランニングエコノミーの測定値ではありません。上下動の大小だけで走行効率を評価しません。'


def _saved(root, session_id):
    saved = list_com_runs(root, session_id)
    if not saved:
        return
    with st.expander('保存済みの重心動態解析'):
        run = st.selectbox('保存データ', saved, format_func=lambda p: p.name, key='com_saved_run')
        paths = [run / name for name in FILES]
        if not all(p.is_file() and not _is_link(p) for p in paths):
            st.warning('保存ファイルの一部が見つかりません。')
            return
        st.caption(str(run))

        def archive():
            with SpooledTemporaryFile(max_size=4_000_000) as buffer:
                with ZipFile(buffer, 'w', compression=ZIP_DEFLATED) as bundle:
                    for item in paths:
                        if _is_link(item):
                            raise OSError('保存ファイルのリンクは読み込めません。')
                        bundle.write(item, item.name)
                buffer.seek(0)
                return buffer.read()

        st.download_button('CSV・JSON一括ダウンロード', data=archive, file_name=f'{run.name}.zip',
                           mime='application/zip', on_click='ignore', key='com_saved_download')


def _cached_frame(staging, condition, upload, frame_id, purpose):
    key = f'com_image_{purpose}'
    signature = upload.file_id, frame_id
    item = st.session_state.get(key)
    if item is None or item[0] != signature:
        with staging({condition: upload}) as paths:
            item = signature, fetch_frame(paths[condition], frame_id)
        st.session_state[key] = item
    return item[1]


def _probe(staging, condition, upload):
    cache = st.session_state.setdefault('com_probes', {})
    old = cache.get(condition)
    if old is None or old[0] != upload.file_id:
        with staging({condition: upload}) as paths:
            old = upload.file_id, inspect_video(paths[condition])
        cache[condition] = old
    return old[1]


def _baseline(root, session, side, facing):
    entries = {b['baseline_id']: b for b in list_baselines(root, session['participant_id'])
               if (b['aggregate']['side'], b['aggregate']['facing']) == (side, facing)}
    if not entries:
        st.caption('同じ身体側・向きの立位基準は未登録です。「基準姿勢との比較」で登録できます。')
        return None
    selected = st.selectbox('立位基準（任意）', [None, *entries],
                            format_func=lambda i: (entries[i].get('name') or i) if i else '使用しない', key='com_baseline')
    if selected and st.checkbox('立位と走行で撮影角度・カメラ位置・水平が概ね同じ', key=f'com_baseline_match_{selected}'):
        agg = entries[selected]['aggregate']
        return dict(baseline_id=selected, side=side, facing=facing, trunk_angle_deg=agg['trunk_angle_deg'])
    return None


def _settings(root, session):
    with st.expander('全条件共通：撮影・解析設定', expanded=True):
        a, b, c = st.columns(3)
        speed = a.number_input('速度（km/h）', min_value=.1, max_value=100., value=None, key='com_speed')
        incline = b.number_input('傾斜（%）', min_value=-50., max_value=50., value=0., key='com_incline')
        shoes = c.text_input('シューズ（比較時は必須）', max_chars=120, key='com_shoes').strip()
        a, b, c = st.columns(3)
        side = a.radio('カメラに近い身体側', ('left', 'right'), format_func=lambda s: '左' if s == 'left' else '右', key='com_side')
        facing = b.radio('画面内で走る向き', ('right', 'left'), format_func=lambda s: '右向き' if s == 'right' else '左向き', key='com_facing')
        model = c.selectbox('人体係数セット', MODELS, format_func=lambda m: f"de Leva {'F' if m.endswith('female') else 'M'}",
                            key='com_anthro')
        matched = st.checkbox('N・A・Pの速度・傾斜・シューズ・撮影方向・カメラ位置・照明を統一した', key='com_matched')
        camera_notes = st.text_input('撮影条件メモ（高さ・距離・水平・露出など）', max_chars=500, key='com_camera_notes')
        a, b, c = st.columns(3)
        confidence = a.slider('ランドマーク信頼度しきい値', .1, 1., .5, .05, key='com_confidence')
        kind = b.selectbox('高さの平滑化', ('none', 'savgol'), format_func=lambda v: 'なし' if v == 'none' else 'Savitzky–Golay', key='com_filter')
        window = c.selectbox('窓幅（フレーム）', tuple(range(3, 32, 2)), index=1, disabled=kind == 'none', key='com_window')
        with st.expander('任意：Jへの換算（質量未入力でも解析可能）'):
            mass = st.number_input('質量（kg）', min_value=.1, max_value=500., value=None, key='com_mass')
        baseline = _baseline(root, session, side, facing)
    return (speed, incline, shoes, side, facing, model, confidence, FilterSettings(kind, window), mass, baseline, camera_notes), matched


def _trial_settings(staging, c, upload, speed, incline, shoes, side, facing, model, confidence, filters, mass, baseline, camera_notes):
    key = f'com_input_{c}_{upload.file_id}'
    info = _probe(staging, c, upload)
    duration = info.duration_s
    if duration > MAX_DURATION_S or duration < .001:
        raise ValueError('6分の全体動画は末尾区間を切り出してください（読込上限300秒）。')
    st.caption(f'動画 {duration:.3f} s · {info.width} × {info.height} px · 公称 {info.fps:.2f} FPS')
    col1, col2 = st.columns(2)
    order = col1.number_input(f'{c} 試行順', min_value=1, step=1, value=list(CONDITIONS).index(c) + 1, key=key+'_order')
    rest = col2.number_input(f'{c} 直前の休憩（s）', min_value=0., value=0., key=key+'_rest')
    elapsed = col1.number_input(f'{c} 実際の走行時間（s）', min_value=0.001, value=max(360., duration), key=key+'_duration')
    source = col2.selectbox(f'{c} データの由来', tuple(_SOURCE_LABELS), format_func=_SOURCE_LABELS.get, key=key+'_source')
    # Recording and trial clocks remain distinct; interval widgets refer to the uploaded file.
    offset = st.number_input(f'{c} 動画開始時の走行経過（s、任意）', min_value=0., value=None, key=key+'_offset')
    start = col1.number_input(f'{c} 解析開始（動画内秒）', min_value=0., max_value=duration, value=max(0., duration - 30),
                              step=.1, format='%.3f', key=key+'_start')
    end = col2.number_input(f'{c} 解析終了（動画内秒）', min_value=0., max_value=duration, value=duration,
                            step=.1, format='%.3f', key=key+'_end')
    if not start < end or (offset or 0.) + end > elapsed + 1e-8:
        raise ValueError('動画内の解析区間が実際の走行時間に収まるように指定してください。')
    if (end - start) * info.fps > MAX_INFERENCE_FRAMES + 1:
        raise ValueError(f'選択区間が長すぎます。{MAX_INFERENCE_FRAMES:,}フレーム以下にしてください。')
    scale = None
    if st.checkbox(f'{c} 既知長で実距離を校正する', key=key+'_calibrate'):
        st.caption('カメラを固定し、ランナーの運動面に近い校正物の2端を指定。水平・透視誤差は補正しません。')
        calibration_frame = st.number_input(f'{c} 校正物が見えるフレームID（0始まり）', min_value=0,
                                             max_value=min(MAX_DECODED_FRAMES, info.frame_count) - 1, value=0, step=1, key=key+'_cal_frame')
        frame = _cached_frame(staging, c, upload, calibration_frame, f'cal_{c}')
        scale = calibration_picker(frame, calibration_frame, f'{key}_pick_{calibration_frame}')
        if scale is None:
            return None
    if speed is None:
        st.info('測定時の速度を入力してください。')
        return None
    trial = Trial(c, order, speed, incline, elapsed, start, end, shoes, rest, side, facing, source)
    provenance = dict(video_info=asdict(info), video_trial_start_seconds=offset, camera_notes=camera_notes,
                      analysis_interval_timebase='uploaded video, [start, end)',
                      analysis_start_trial_seconds=None if offset is None else offset + start,
                      analysis_end_trial_seconds=None if offset is None else offset + end)
    return trial, model, confidence, filters, scale, mass, baseline, provenance


def _extract(staging, c, upload, configuration, model_path):
    trial, model, confidence, filters, scale, mass, baseline, provenance = configuration
    progress = st.progress(0., text=f'{c}：MediaPipe VIDEO 解析中…')
    try:
        with staging({c: upload}) as paths:
            estimator = PoseEstimator(model_path)
            try:
                extracted = process_video(paths[c], {c: (trial.analysis_start_seconds, trial.analysis_end_seconds)}, estimator, progress.progress)
            finally:
                estimator.close()
        with upload.getbuffer() as data:
            video_hash = sha256(data).hexdigest()
        result = analyze_trial(extracted.segments[c], trial, model=model, confidence=confidence, filters=filters,
                               calibration=scale, mass_kg=mass, baseline=baseline)
        return result, provenance | dict(video_sha256=video_hash, video_warnings=extracted.warnings,
                                         model_sha256=sha256(Path(model_path).read_bytes()).hexdigest())
    finally:
        progress.empty()


def _number(value, suffix='', digits=2):
    return 'N/A' if value is None else f'{value:.{digits}f}{suffix}'


def _review(result, provenance, state_key):
    st.markdown(f'**{result.trial.condition}：{CONDITIONS[result.trial.condition]}**')
    if result.trial.source != 'measurement_video':
        st.warning(f'{_SOURCE_LABELS[result.trial.source]}。研究の実測結果として使用しないでください。')
    for warning in provenance['video_warnings']:
        st.warning(warning)
    st.caption('周期候補は手前側の足首が腰に対して最も前方になる付近です。同側の候補間を1周期とし、接地は検証していません。ピッチは1周期に2ステップと仮定した推定値です。')
    mode = st.radio('周期の区切り', ('auto', 'manual'), format_func=lambda mode: '自動候補を使う' if mode == 'auto' else 'フレームIDを編集',
                    horizontal=True, key=state_key+'_mode')
    text = ', '.join(map(str, result.candidates))
    if mode == 'manual':
        text = st.text_area('周期境界のフレームID（昇順、空白またはカンマ区切り）', value=text, key=state_key+'_edited')
    else:
        st.caption(f'候補フレームID：{text or "なし"}')
    boundaries = parse_boundaries(text)
    cycles = trial_cycles(result, boundaries)
    checked = st.checkbox('映像と候補のタイミングを目視確認した', key=f'{state_key}_checked_{sha256(text.encode()).hexdigest()[:16]}')
    if not checked:
        st.caption('周期境界は未確認です。周期・ピッチ・上下動は暫定値です。')
    return boundaries, cycles, dict(boundary_mode=mode, reviewed_by_user=checked, used_boundary_frame_ids=boundaries)


def _dashboard(staging, upload, result, boundaries, cycles, summary, state_key):
    rows = result.trajectory
    unit = summary['height_unit']
    a, b, c, d = st.columns(4)
    a.metric('推定重心上下動・周期平均', _number(summary['com_vertical_oscillation_mean'], ' '+unit))
    b.metric('Hip Midpoint 上下動・周期平均', _number(summary['hip_vertical_oscillation_mean'], ' '+unit))
    c.metric('位置エネルギー変化幅・周期平均', _number(summary['potential_energy_change_j_per_kg'], ' J/kg', 3))
    st.caption(f"推定重心上下動の中央値 {_number(summary['com_vertical_oscillation_median'], ' '+unit)} · 標準偏差 {_number(summary['com_vertical_oscillation_std'], ' '+unit)}。COMとHip Midpointの集計対象周期は欠損により異なります。")
    d.metric('COM有効フレーム率', f"{summary['valid_frame_ratio']:.1%}")
    extras = [f"体幹前傾角 {_number(summary['trunk_angle_mean_deg'], '°')}",
              f"腰の相対位置 {_number(summary['hip_relative_position_mean'], '（脚長比）', 3)}",
              f"推定ピッチ {_number(summary['cadence_spm'], ' steps/min', 1)}",
              f"平均周期時間 {_number(summary['mean_cycle_duration_s'], ' s', 3)}",
              f"タイミング有効周期内の推定ステップ数 {summary['estimated_steps_in_valid_timing_cycles']}",
              f"COM有効周期 {summary['valid_cycle_count']}/{len(cycles)}"]
    if result.baseline:
        extras.append(f"立位基準からの体幹角度差 {_number(summary['baseline_trunk_delta_mean_deg'], '°')}")
    if summary['potential_energy_change_j'] is not None:
        extras.append(f"位置エネルギー変化幅 {_number(summary['potential_energy_change_j'], ' J')}")
    st.caption(' · '.join(extras))
    if not result.calibration:
        st.info('未校正：高さは px。cm・J/kg・Jは算出しません。')
    if not cycles or not summary['valid_cycle_count']:
        st.warning('全身COMが揃った有効周期がありません。撮影範囲・遮蔽・信頼度・周期候補を確認してください。欠損は 0 として扱いません。')
    left, right = st.columns([2, 3])
    with left:
        index = (st.slider('動画フレームを確認', 0, len(rows)-1, len(rows)//2, key=state_key+'_seek') if len(rows) > 1 else 0)
        row = rows[index]
        image = _cached_frame(staging, result.trial.condition, upload, row['frame_id'], 'dashboard')
        st.image(overlay(image, result, index), channels='BGR', width='stretch')
        st.caption(f"動画内 {row['timestamp_ms']/1000:.3f} s · frame {row['frame_id']} · 高さ {_number(row['estimated_com_height'], ' '+unit)} · 使用部位 {len(row['usable_segments'])}/14")
        if not row['valid']:
            st.warning('このフレームでは全身COMを推定できません。欠損部位：' + '、'.join(row['missing_segments']))
    with right:
        processed = st.toggle('処理後の高さを表示（周期集計も処理後）', value=True, key=state_key+'_processed')
        st.plotly_chart(trace_figure(result, boundaries, processed=processed, cursor_s=row['timestamp_ms']/1000), key=state_key+'_plot')
    with st.expander('測定品質・周期別データ'):
        st.write(f"欠損 {summary['missing_frame_count']}/{summary['frame_count']} フレーム · {'校正済み' if result.calibration else '未校正'}")
        if result.calibration:
            st.caption(f'{result.calibration.scale:.7f} m/px · 校正フレームID {result.calibration.frame_id}')
        times = [r['timestamp_ms']/1000 for r in rows]
        missing = [True if not r['valid'] else None for r in rows]
        gaps = [{'開始 (s)': times[a], '最終欠損 (s)': times[b-1], 'フレーム数': b-a} for a, b in valid_runs(missing, times)]
        if gaps:
            st.dataframe(pd.DataFrame(gaps), hide_index=True)
        if cycles:
            st.dataframe(pd.DataFrame(cycles), hide_index=True)
        st.caption('位置エネルギーは周期内の最大−最小です。周期平均を合算して代謝量に換算することはできません。')


def com_page(root, session, model_path, staging):
    st.subheader('重心動態解析')
    st.caption(_SCOPE)
    st.caption('A・Pは骨盤の前傾／後傾を意識した条件名です。動画の腰ランドマークだけでは解剖学的骨盤角度の変化は確認できません。静止姿勢の位置と走行中の上下動振幅は異なる指標です。')
    if session is None:
        st.info('プロジェクト管理で匿名の被験者セッションを作成し、選択してください。')
        return
    sid = session['session_id']
    st.write(f"対象：{session['participant_id']} · {session['measurement_date']}")
    _saved(root, sid)
    st.caption('同じ速度で各6分、末尾30秒が予定区間です。撮影時のフレームレートを維持して動画を切り出してください。映像はこのPC内でのみ処理します。')
    uploads = {c: col.file_uploader(f'{c}：{label}の動画', ('mp4', 'mov'), key=f'com_clip_{sid}_{c}')
               for (c, label), col in zip(CONDITIONS.items(), st.columns(3))}
    uploads = {c: u for c, u in uploads.items() if u is not None}
    common, matched = _settings(root, session)
    records = st.session_state.setdefault('com_analyses', {})
    configs, active = {}, {}
    for c in list(records):
        if c not in uploads or records[c][0][:2] != (sid, uploads[c].file_id):
            del records[c]
    for c, upload in uploads.items():
        with st.expander(f'{c}：解析区間と校正', expanded=True):
            try:
                config = _trial_settings(staging, c, upload, *common)
            except _ERRORS as error:
                st.error(str(error))
                continue
            if config is not None:
                configs[c] = ((sid, upload.file_id, config), config)
    if configs and st.button('選択された動画を解析', type='primary', key='com_analyze'):
        for c, (signature, config) in configs.items():
            if c in records and records[c][0] == signature:
                continue
            try:
                result, provenance = _extract(staging, c, uploads[c], config, model_path)
                records[c] = signature, result, provenance
            except _ERRORS as error:
                st.error(f'{c}：動画を解析できません: {error}')
    for c, (signature, _) in configs.items():
        if c in records and records[c][0] == signature:
            active[c] = records[c][1:]
    if not active:
        return
    reviewed, invalid = {}, False
    for c, (result, provenance) in active.items():
        key = 'com_result_' + sha256(repr(configs[c][0]).encode()).hexdigest()[:24]
        with st.expander(f'{c}：周期の確認・修正', expanded=True):
            try:
                reviewed[c] = (*_review(result, provenance, key), key)
            except ValueError as error:
                st.error(f'{c}：{error}')
                invalid = True
    if invalid:
        return
    cycles = {c: data[1] for c, data in reviewed.items()}
    analyses = {c: data[0] for c, data in active.items()}
    summaries = {c: trial_summary(result, cycles[c]) for c, result in analyses.items()}
    selected = st.radio('重心可視化を表示する条件', list(active), horizontal=True, key='com_visible')
    try:
        _dashboard(staging, uploads[selected], analyses[selected], *reviewed[selected][:2], summaries[selected], reviewed[selected][3])
    except _ERRORS as error:
        st.warning(f'フレーム画像を表示できません: {error}')
    st.subheader('N・A・P間のフォーム特徴量の差')
    st.caption('1人・各1試行の記述的比較です。有意差や因果関係を示すものではありません。符号は列名どおりの引き算です。')
    dimensions = {(p.width, p.height) for result in analyses.values() for p in result.poses}
    hashes = [p['video_sha256'] for r, p in active.values() if r.trial.source == 'measurement_video']
    comparison, warnings = compare_trials(summaries, matched_setup=matched, same_dimensions=len(dimensions) == 1,
                                          duplicate_measurement=len(set(hashes)) != len(hashes))
    for warning in warnings:
        st.warning(warning)
    if comparison:
        if any(not review[2]['reviewed_by_user'] for review in reviewed.values()):
            st.warning('周期境界が未確認の条件があります。上下動・位置エネルギーの変化幅・推定ピッチの比較は暫定値です。')
        table = pd.DataFrame(comparison)
        table.insert(0, '指標', [METRICS[x][0] for x in table.pop('metric_name')])
        st.dataframe(table, hide_index=True)
        units = {s['height_unit'] for s in summaries.values()}
        comparable = not any('条件差は算出しません' in w and not w.startswith('校正状態') for w in warnings)
        if len(units) == 1 and (units == {'cm'} or len(dimensions) == 1) and comparable:
            fig = cycle_figure(cycles, 'vertical_oscillation', next(iter(units)), '推定重心上下動（周期ごと）')
            if fig is not None:
                st.plotly_chart(fig, key='com_compare_height')
        for unit, suffix in (('J/kg', '_per_kg'), ('J', '')):
            fig = cycle_figure(cycles, 'potential_energy_change_j'+suffix, unit, '上下方向の位置エネルギー変化幅（周期ごと）')
            if fig is not None and comparable and all(analyses[c].calibration is not None for c in CONDITIONS):
                st.plotly_chart(fig, key=f'com_compare_energy_{suffix}')
    if st.button('現在の解析をCSV・JSONとして保存', key='com_save'):
        provenance = {c: active[c][1] | reviewed[c][2] for c in active}
        hashes = {p['model_sha256'] for p in provenance.values()}
        if len(hashes) != 1:
            st.error('モデルファイルが途中で変わりました。同じモデルで全条件を再解析してください。')
            return
        model_info = dict(model_name=Path(model_path).name, model_sha256=next(iter(hashes)),
                          model_version='lite/float16/1 (default distribution)' if Path(model_path) == DEFAULT_MODEL else 'custom',
                          model_distribution=MODEL_URL if Path(model_path) == DEFAULT_MODEL else None,
                          pose_running_mode='VIDEO', pose_estimator_options=dict(processing_width=640, detection=.5, presence=.5, tracking=.5))
        try:
            path = save_com_run(root, sid, analyses=analyses, cycles=cycles, summaries=summaries, comparison=comparison,
                                provenance=provenance, model_info=model_info, matched_setup=matched, comparison_warnings=warnings)
        except _ERRORS as error:
            st.error(f'CSV・JSONを保存できません: {error}')
        else:
            st.success(f'保存しました：{path}')
            st.caption('次の画面更新から「保存済みの重心動態解析」でダウンロードできます。')
