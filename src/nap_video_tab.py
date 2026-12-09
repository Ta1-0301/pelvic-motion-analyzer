"""Optional manual running-marker workflow; no marker interpolation or tracking."""
from dataclasses import asdict
from hashlib import sha256

import cv2
import pandas as pd
import streamlit as st

from pose_estimator import PoseEstimator
from .nap_analysis import LABELS, validation_statistics, video_rows
from .nap_store import records, save_video_result
from .nap_tab import _check_model, _mirrored, marker_input, validation_view
from .reference_images import BLUR_THRESHOLD, blur_score
from .reference_pipeline import estimate_oriented
from .reference_tab import _format, _settings
from .video_processor import fetch_frame, inspect_video, process_video


class OrientedEstimator:
    def __init__(self, model, confidence, mirrored):
        self.inner = PoseEstimator(model, confidence=confidence)
        self.mirrored = mirrored

    @property
    def last_error(self):
        return self.inner.last_error

    def estimate(self, image, timestamp_ms):
        return estimate_oriented(self.inner, image, self.mirrored, timestamp_ms)

    def close(self):
        self.inner.close()


def _metadata(stage, upload):
    current = st.session_state.get('nap_video_probe')
    if current is None or current[0] != upload.file_id:
        with stage({'nap': upload}) as paths:
            info = inspect_video(paths['nap'])
        with upload.getbuffer() as buffer:
            digest = sha256(buffer).hexdigest()
        current = (upload.file_id, info, digest)
        st.session_state['nap_video_probe'] = current
    return current[1:]


def _frame(stage, upload, frame_id):
    current = st.session_state.get('nap_video_preview')
    token = (upload.file_id, frame_id)
    if current is None or current[0] != token:
        with stage({'nap': upload}) as paths:
            current = (token, fetch_frame(paths['nap'], frame_id))
        st.session_state['nap_video_preview'] = current
    return current[1]


def _saved(root, participant, sid, bid, key):
    items = {path.name: (path, data) for path, data in records(root, participant, 'running')
             if data['session_id'] == sid and data['baseline_id'] == bid}
    if not items:
        return
    with st.expander('保存済みの走行連携 CSV'):
        selected = st.selectbox('走行解析', list(items), key=f'{key}_saved')
        path, _ = items[selected]
        for name in ('running_frames.csv', 'running_summary.csv', 'running_validation.csv',
                     'running_validation_by_class.csv', 'running_confusion_matrix.csv'):
            if (path / name).is_file():
                st.download_button(name, (path / name).read_bytes(), file_name=name, key=f'{key}_{name}', on_click='ignore')


def running_page(root, session, baseline, calibration, model, stage, key):
    sid, participant, bid = session['session_id'], session['participant_id'], baseline['baseline_id']
    _saved(root, participant, sid, bid, key)
    st.info('走行時の ASIS・PSIS は自動追跡しません。各フレームで実物マーカーを手動指定します。未指定・遮蔽・低信頼度のフレームは保留で、補間しません。')
    if baseline['nap']['reference']['angle'] is None:
        st.warning('有効なマーカー付き立位基準が必要です。姿勢変化だけを見る場合は既存の「基準姿勢との比較」を利用できます。')
        return
    upload = st.file_uploader('走行動画（MP4 / MOV）', ('mp4', 'mov'), max_upload_size=200, key=f'{key}_upload')
    if not upload:
        return
    info, digest = _metadata(stage, upload)
    token = f'{key}_{upload.file_id}'
    st.caption(f'{info.width}×{info.height} · {info.fps:.2f} fps · {info.duration_s:.3f} 秒。0始まりのデコードフレーム番号を使用します。')
    cols = st.columns(2)
    start = cols[0].number_input('走行区間の開始（秒、含む）', min_value=0., max_value=info.duration_s,
                                 value=0., format='%.3f', key=f'{token}_start')
    end = cols[1].number_input('走行区間の終了（秒、含まない）', min_value=0., max_value=info.duration_s,
                               value=info.duration_s, format='%.3f', key=f'{token}_end')
    settings = _settings(token, baseline['settings'])
    mirrored = _mirrored(token)
    signature = (token, start, end, settings, mirrored)
    if st.button('選択区間を VIDEO モードで解析', disabled=start >= end, key=f'{token}_extract'):
        st.session_state.pop('nap_video_run', None)
        if settings.confidence != baseline['settings']['confidence']:
            raise ValueError('検出しきい値は基準と同じ設定にしてください。')
        model_info = _check_model(baseline, model, mode='VIDEO')
        with stage({'nap': upload}) as paths, st.spinner('走行区間を解析中…'):
            estimator = OrientedEstimator(model, settings.confidence, mirrored)
            try:
                data = process_video(paths['nap'], {'run': (start, end)}, estimator, require_constant_rate=True)
            finally:
                estimator.close()
        st.session_state['nap_video_run'] = signature, data, {}, {}, model_info
    pending = st.session_state.get('nap_video_run')
    if not pending or pending[0] != signature:
        return
    _, data, placements, truths, model_info = pending
    poses = data.segments['run']
    for warning in data.warnings:
        st.warning(warning)
    if len({(pose.width, pose.height) for pose in poses}) != 1:
        raise ValueError('選択区間の解像度が変化しています。一定の動画を使用してください。')
    apply = bool(calibration and st.checkbox('静止校正の境界を走行フレームに探索的に適用する', key=f'{token}_apply'))
    if apply:
        st.warning('静止と走行で妥当性は同じではありません。独立したフレーム基準がある場合のみ正解ラベルを入力してください。隣接フレームは独立標本ではありません。静止画像の精度には加えません。')
    eligible_truth = apply and sid not in calibration['input_session_ids']
    if apply and not eligible_truth:
        st.caption('走行で正解ラベルを入力する場合は基準・校正と別の測定セッションを使用してください。')
    options = {pose.frame_id: pose.timestamp_s for pose in poses}
    frame_id = st.selectbox('マーカーを確認するフレーム', list(options),
                            format_func=lambda i: f'#{i} · {options[i]:.3f} s', key=f'{token}_frame')
    frame = _frame(stage, upload, frame_id)
    st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), width=400, caption='元フレーム（左右反転は入力設定に従う）')
    with st.expander('このフレームの ASIS・PSIS を指定', expanded=True):
        mark_key = f'{token}_{frame_id}'
        placement = marker_input(frame, mark_key)
        truth = st.selectbox('外部基準による正解ラベル（走行評価用、任意）', LABELS, index=None,
                             key=f'{mark_key}_truth') if eligible_truth else truths.get(frame_id)
        if st.button('フレームの指定を反映', key=f'{mark_key}_add'):
            if placement and placement['markers']:
                placements[frame_id] = placement | {'blurry': blur_score(frame) < BLUR_THRESHOLD}
            else:
                placements.pop(frame_id, None)
            if eligible_truth and truth in LABELS:
                truths[frame_id] = truth
            elif eligible_truth:
                truths.pop(frame_id, None)
    base = {'reference': baseline['nap']['reference'], 'aggregate': baseline['aggregate']}
    selected_calibration = calibration if apply else None
    rows, summary = video_rows(poses, base, settings, placements, selected_calibration, truths if eligible_truth else None)
    st.caption(f'指定区間に {summary["total_frames"]} フレーム、マーカー手動指定 {summary["annotated_frames"]} フレーム、有効角度 {summary["valid_angles"]} フレーム。')
    st.metric('手動指定した有効フレームの角度差の中央値', _format(summary['median_delta_deg'], '°', signed=True))
    st.caption('有効フレームだけの中央値です。未指定・欠測が多いと区間全体の代表値とは言えません。')
    st.dataframe(pd.DataFrame(rows)[['frame_id', 'timestamp_s', 'delta_pelvic_angle', 'predicted_label', 'reason']], hide_index=True)
    stats = None
    if eligible_truth:
        stats = validation_statistics([row | dict(participant_id=participant, session_id=sid) for row in rows])
        if stats:
            st.markdown('**走行のみ・フレーム単位の探索的検証**')
            validation_view(stats, unit='フレーム')
    if st.button('走行連携の結果をローカルに保存', key=f'{token}_save'):
        provenance = dict(video_sha256=digest, interval_s=(start, end), video_info=asdict(info), model=model_info,
                          settings=asdict(settings), mirrored=mirrored, warnings=data.warnings,
                          calibration_version=selected_calibration['calibration_version'] if apply else None,
                          static_rules_applied=apply, placements={str(i): v for i, v in placements.items()})
        path = save_video_result(root, sid, bid, rows=rows, summary=summary, provenance=provenance, validation=stats)
        st.success(f'保存しました：{path.name}')
        st.download_button('保存した走行フレーム CSV を取得', (path / 'running_frames.csv').read_bytes(),
                           file_name='running_frames.csv', key=f'{token}_preview_download', on_click='ignore')
