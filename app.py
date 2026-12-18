"""Pelvic Motion Analyzer — local Streamlit workflow for pose and COM comparisons."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import date
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import pandas as pd
import streamlit as st

from pose_estimator import DEFAULT_MODEL
from src.analysis_pipeline import AnalysisSettings, POSTURES, VideoSelection, run_static_analysis
from src.data_export import create_session, list_analyses, list_sessions, load_analysis, save_analysis
from src.com_tab import com_page
from src.nap_tab import TAB as NAP_TAB, nap_page
from src.reference_tab import reference_page
from src.video_processor import MAX_DECODED_FRAMES, fetch_frame, inspect_video
from src.visualization import bar_figure, timeline_figure

OUTPUT = Path(__file__).resolve().parent / "data" / "output"
VIDEO_HINT = "再生・デコードできない場合はMP4（H.264 / yuv420p）へ変換してください。撮影フレームレートは維持してください。"


@contextmanager
def staged_uploads(uploads):
    """Process only on localhost. No original names or permanent input paths are needed."""
    with TemporaryDirectory(prefix="pelvic_motion_") as folder:
        paths = {}
        for label, upload in uploads.items():
            suffix = Path(upload.name).suffix.lower()
            if suffix not in {".mp4", ".mov"}:
                raise ValueError("入力形式はMP4またはMOVです。")
            path = Path(folder) / f"clip_{label}{suffix}"
            # Write the memoryview directly rather than duplicating a large upload.
            with upload.getbuffer() as data, path.open("xb") as destination:
                destination.write(data)
            paths[label] = path
        yield paths


def project_page():
    st.subheader("新規測定セッション")
    st.caption("実名ではなく匿名IDを使用してください。")
    with st.form("new_session", clear_on_submit=True):
        participant = st.text_input("被験者ID", placeholder="P001", max_chars=80)
        measured = st.date_input("測定日", value=date.today())
        conditions = st.text_area("測定条件（撮影位置、距離、衣服など）", max_chars=2000)
        submitted = st.form_submit_button("セッションを作成")
    if submitted:
        try:
            session = create_session(OUTPUT, participant.strip(), measured, conditions)
        except (ValueError, OSError) as error:
            st.error(f"作成できません: {error}")
        else:
            st.session_state["active_session"] = session["session_id"]
            st.success(f"{session['participant_id']} のセッションを作成しました。")
    sessions = list_sessions(OUTPUT)
    st.subheader("過去の測定セッション")
    if not sessions:
        st.info("保存されたセッションはありません。")
        return []
    st.dataframe(pd.DataFrame([{
        "被験者ID": s["participant_id"], "測定日": s["measurement_date"],
        "セッションID": s["session_id"], "保存済み解析": len(list_analyses(OUTPUT, s["session_id"])),
    } for s in sessions]), hide_index=True)
    return sessions


def _probes(uploads):
    signature = tuple((label, upload.file_id, upload.size) for label, upload in uploads.items())
    cached = st.session_state.get("video_probes")
    if cached and cached[0] == signature:
        return cached[1]
    with staged_uploads(uploads) as paths:
        values = {label: inspect_video(path) for label, path in paths.items()}
    st.session_state["video_probes"] = signature, values
    return values


def _interval(label, probe, key, defaults):
    duration = float(probe.duration_s)
    step = _slider_step(probe)
    return st.slider(f"{label} の開始・終了時刻 (秒)", 0.0, duration, defaults,
                     step=step, format="%.3f", key=key)


def _slider_step(probe):
    # Use one binary-exact grid for all boundaries, avoiding phantom overlaps.
    desired = min(0.01, 1 / probe.fps, probe.duration_s / 10)
    return 2.0 ** math.floor(math.log2(desired))


def measure_page(session):
    st.subheader("動画アップロードとN・A・P区間指定")
    if session is None:
        st.info("先に「プロジェクト管理」でセッションを作成してください。")
        return
    st.write(f"被験者 **{session['participant_id']}** · {session['measurement_date']}")
    st.caption("ラベルは手動で割り当てます。N=Neutral、A=Anterior、P=Posterior。姿勢を自動判定しません。")
    from src.model_tabs import measurement_options
    if measurement_options(OUTPUT, session, staged_uploads):
        return
    choice = st.radio("測定方法", ("A：N・A・Pを別動画で指定", "B：1本の動画内で3区間を指定"))
    separate = choice.startswith("A")
    labels = POSTURES if separate else ("all",)
    uploads = {}
    for label in labels:
        upload = st.file_uploader(f"{label if separate else '共通'} 動画 (MP4 / MOV)", type=["mp4", "mov"],
                                  key=f"upload_{session['session_id']}_{label}")
        if upload is not None:
            uploads[label] = upload
    if not uploads:
        st.info("解析する動画をアップロードしてください。")
    infos = {}
    if uploads:
        try:
            infos = _probes(uploads)
        except (ValueError, OSError, RuntimeError, cv2.error) as error:
            st.error(f"動画を読み込めません: {error}")
            st.info(VIDEO_HINT)
    ranges = {}
    for label, probe in infos.items():
        upload = uploads[label]
        with st.expander(f"{label if separate else '共通'} 動画プレビュー", expanded=not separate):
            st.video(upload, format="video/quicktime" if upload.name.lower().endswith(".mov") else "video/mp4")
            st.write(f"{probe.fps:.3g} FPS · {probe.width} × {probe.height} px · 約 {probe.duration_s:.3f} 秒（メタデータ）")
            st.caption(VIDEO_HINT)
            preview_key = f"preview_{label}_{upload.file_id}"
            frame_id = st.number_input("再生できない場合：表示するフレーム番号（0始まり）", min_value=0,
                                       max_value=min(probe.frame_count, MAX_DECODED_FRAMES) - 1,
                                       step=1, key=f"{preview_key}_index")
            if st.button("フレームを表示", key=preview_key):
                try:
                    with staged_uploads({label: upload}) as paths:
                        frame = fetch_frame(paths[label], frame_id)
                    st.image(frame, channels="BGR", caption=f"フレーム {frame_id} · 公称FPS換算で {frame_id / probe.fps:.3f} 秒（VFRは概算）")
                except (OSError, ValueError, cv2.error) as error:
                    st.error(f"フレームを表示できません: {error}")
        if separate:
            ranges[label] = {label: _interval(label, probe, f"range_{label}_{upload.file_id}", (0., probe.duration_s))}
        else:
            ranges[label] = {}
            step = _slider_step(probe)
            boundaries = [0., *(round(probe.duration_s*i/(3*step))*step for i in (1, 2)), probe.duration_s]
            for i, posture in enumerate(POSTURES):
                bounds = (boundaries[i], boundaries[i+1])
                ranges[label][posture] = _interval(posture, probe, f"range_{posture}_{upload.file_id}", bounds)
    col1, col2 = st.columns(2)
    with col1:
        facing = st.radio("入力映像での向き（画面の左／右）", ("right", "left"), index=None,
                          key=f"facing_{session['session_id']}",
                          format_func=lambda v: "画面の右を向く" if v == "right" else "画面の左を向く")
    with col2:
        side = st.radio("カメラから見えている解剖学的な側", ("left", "right"), index=None,
                        key=f"side_{session['session_id']}",
                        format_func=lambda v: "被験者の左側" if v == "left" else "被験者の右側")
    shared_camera = not separate or st.checkbox("3本とも向き・見えている側・画角・撮影距離を揃えた", key=f"shared_camera_{session['session_id']}_{tuple(u.file_id for u in uploads.values())}")
    checked = st.checkbox("水準器や基準線でカメラの水平を確認した（自動補正はしません）")
    if not checked:
        st.warning("水平未確認。カメラの傾きが体幹角度に含まれる可能性があります。")
    with st.expander("品質設定と保存オプション"):
        conf = st.slider("visibility / presence のしきい値", 0.10, 1.00, 0.50, 0.05)
        window = st.slider("移動平均の窓（フレーム、1は無効）", 1, 31, 5)
        jump = st.slider("座標ジャンプの速度しきい値（正規化座標 / 秒）", 0.5, 10., 4., 0.5)
        save_images = st.checkbox("代表フレームPNGもローカル保存する", help="未選択では画像は今回のブラウザセッションのみに保持します。")
        export_world = st.checkbox("MediaPipeの推定world座標をCSVに含める（実測座標ではありません）")
    ready = len(ranges) == len(labels) and shared_camera and facing is not None and side is not None
    if not st.button("N・A・Pを解析して保存", type="primary", disabled=not ready):
        return
    progress = st.progress(0., text="動画を解析中…")
    try:
        with staged_uploads(uploads) as paths:
            sources = [VideoSelection(paths[label], ranges[label]) for label in labels]
            result, metadata, images = run_static_analysis(
                sources, AnalysisSettings(facing, side, checked, conf, window, jump, export_world), DEFAULT_MODEL,
                progress=lambda fraction: progress.progress(fraction, text="動画を解析中…"),
            )
        fields = {key: session[key] for key in ("participant_id", "session_id")}
        summary = [fields | row for row in result.summary]
        run = save_analysis(OUTPUT, session["session_id"], summary=summary, frames=result.frames,
                            landmarks=result.landmarks, metadata=session | metadata,
                            images=images if save_images else None)
    except (ValueError, RuntimeError, OSError, cv2.error) as error:
        progress.empty()
        st.error(f"解析できません: {error}")
        st.caption(VIDEO_HINT)
        return
    progress.empty()
    st.session_state["recent_previews"] = (str(run), images)
    st.session_state["latest_run"] = str(run)
    incomplete = [row['posture'] for row in summary if row['hip_displacement_percent'] is None or row['trunk_delta_deg'] is None]
    if incomplete:
        st.warning(f"診断用の結果を保存しました。{', '.join(incomplete)} の比較値に欠損があります。N基準と対象区間の品質を「比較結果」で確認してください。")
    else:
        st.success("保存しました。「比較結果」タブで確認できます。")


def results_page(session):
    st.subheader("N・A・Pの比較結果")
    if session is None:
        st.info("セッションを選択してください。")
        return
    runs = list_analyses(OUTPUT, session["session_id"])
    if not runs:
        st.info("このセッションの解析結果はまだありません。")
        return
    initial = next((index for index, path in enumerate(runs) if str(path) == st.session_state.get("latest_run")), 0)
    run = st.selectbox("保存済み解析", runs, index=initial, format_func=lambda path: path.name,
                       key=f"run_select_{session['session_id']}_{runs[0].name}")
    saved = load_analysis(run)
    summary, frames, metadata = saved["summary"], saved["frames"], saved["metadata"]
    model_info = metadata.get('model')
    saved_model = model_info.get('name') if isinstance(model_info, dict) else model_info
    st.caption(f"保存時のモデル: {saved_model or 'unknown'}")
    st.caption("代表値は各区間の有効な生値の中央値。腰の移動率は脚長基準の変化（%）であり、体幹角度（°）とは別です。")
    st.caption("MediaPipeのHIPはASIS・PSISではありません。この版では骨盤前傾角を測定・表示しません。")
    st.write(f"脚長基準 L: {metadata['reference_leg_length_px']:.2f} px（N画像相当）" if metadata.get("reference_leg_length_px") else "脚長基準 L: N/A")
    table = pd.DataFrame(summary).drop(columns=["pelvic_angle_deg", "participant_id", "session_id"], errors="ignore")
    main_columns = ['posture', 'hip_relative_position', 'hip_displacement_percent', 'trunk_angle_deg',
                    'trunk_delta_deg', 'valid_frame_count', 'total_frame_count', 'valid_frame_fraction']
    st.dataframe(table.reindex(columns=main_columns), hide_index=True, column_config={
        'posture': '姿勢', 'hip_relative_position': '腰の相対位置（比）', 'hip_displacement_percent': 'Nとの腰位置差 (%)',
        'trunk_angle_deg': '体幹前傾角 (°)', 'trunk_delta_deg': 'Nとの体幹角度差 (°)',
        'valid_frame_count': '腰位置の有効数', 'total_frame_count': '対象フレーム数',
        'valid_frame_fraction': st.column_config.NumberColumn('腰位置の有効率', format='percent'),
    })
    with st.expander('指標別の品質・標準偏差'):
        st.dataframe(table.drop(columns=[key for key in main_columns if key != 'posture'], errors='ignore'), hide_index=True)
    for warning in metadata.get("warnings", []):
        st.warning(warning)
    bar_key = st.selectbox("棒グラフの指標", ("hip_relative_position", "hip_displacement_percent", "trunk_angle_deg", "trunk_delta_deg"))
    st.plotly_chart(bar_figure(summary, bar_key), width="stretch")
    time_key = st.selectbox("時系列の指標", ("hip_relative_position", "trunk_angle_deg"))
    st.caption("時刻は各入力動画内の秒数です。別動画が同じ秒数でも同期はされていません。")
    st.plotly_chart(timeline_figure(frames, time_key, compare_smoothing=True), width="stretch")
    st.markdown("#### 代表フレーム")
    recent_path, recent_images = st.session_state.get("recent_previews", (None, {}))
    previews = recent_images if recent_path == str(run) else saved["images"]
    if previews:
        for column, label in zip(st.columns(3), POSTURES):
            with column:
                image = previews.get(label)
                if image is not None:
                    sample = metadata.get("representatives", {}).get(label, {})
                    caption = f"{label} · {sample['timestamp_s']:.3f} 秒" if "timestamp_s" in sample else label
                    st.image(image.read_bytes() if isinstance(image, Path) else image, caption=caption)
                else:
                    st.caption(f"{label}: フレームなし")
    else:
        st.info("この解析には保存された代表画像がありません。数値とグラフは再読み込みできます。")
    with st.expander("エクスポートと解析設定"):
        for name in ("posture_summary.csv", "posture_frames.csv", "landmarks.csv", "session_metadata.json"):
            path = run / name
            st.download_button(name, data=path.read_bytes(), file_name=name,
                               mime="application/json" if name.endswith(".json") else "text/csv", on_click="ignore")
        st.json({key: value for key, value in metadata.items() if key != "warnings"}, expanded=False)


def main():
    st.set_page_config(page_title="Pelvic Motion Analyzer", layout="wide")
    st.title("Pelvic Motion Analyzer")
    st.caption("側面姿勢・推定重心のN・A・P比較 · ローカル処理")
    legacy_hr = os.environ.get('PELVI_ENABLE_LEGACY_HR') == '1'
    labels = ('プロジェクト管理', '動画と測定', '比較結果', '基準姿勢との比較', '重心動態解析', NAP_TAB)
    labels += ('モデル比較', '3D骨格解析')
    if legacy_hr:
        labels += ('心拍モニター', 'ランニングと心拍の同期')
    project, measure, results, reference, com, nap, comparison, skeleton, *heart_tabs = st.tabs(labels, key='workspace_tab', on_change='rerun')
    try:
        with project:
            sessions = project_page()
        active = None
        if sessions:
            ids = {s["session_id"]: s for s in sessions}
            default = st.session_state.get("active_session", next(iter(ids)))
            index = list(ids).index(default) if default in ids else 0
            selected = st.sidebar.selectbox("対象セッション", list(ids), index=index,
                                            format_func=lambda key: f"{ids[key]['participant_id']} · {ids[key]['measurement_date']} · {key[:26]}",
                                            key=f"session_selection_{next(iter(ids))}")
            active = ids[selected]
        with measure:
            measure_page(active)
        with results:
            results_page(active)
        if legacy_hr:
            monitor, running_hr = heart_tabs
            if monitor.open:
                from src.heart_rate_monitor import monitor_page
                with monitor:
                    monitor_page(OUTPUT, active)
            if running_hr.open:
                from src.heart_rate_running import running_heart_rate_page
                with running_hr:
                    running_heart_rate_page(OUTPUT, active, DEFAULT_MODEL, staged_uploads)
        if reference.open:
            with reference:
                reference_page(OUTPUT, active, DEFAULT_MODEL, staged_uploads)
        with com:
            # Keep upload/review widgets mounted when switching to the reference tab.
            com_page(OUTPUT, active, DEFAULT_MODEL, staged_uploads)
        if nap.open:
            with nap:
                nap_page(OUTPUT, active, DEFAULT_MODEL, staged_uploads)
        for tab, kind in ((comparison, 'both'), (skeleton, '3d')):
            if tab.open:
                with tab:
                    from src.model_tabs import workspace
                    workspace(OUTPUT, active, staged_uploads, kind)
    except (OSError, ValueError, KeyError) as error:
        st.error(f"ローカルデータを読み込めません: {error}")


if __name__ == "__main__":
    main()
