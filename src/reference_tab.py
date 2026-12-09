"""Streamlit workflow for registering reference photos and comparing local material."""
from __future__ import annotations

import cv2
import pandas as pd
import plotly.express as px
import streamlit as st

from .reference_analysis import ReferenceSettings
from .reference_charts import annotated_reference, angle_figure, overlay_figure, posture_figure, running_figure
from .reference_images import decode_photo
from .reference_pipeline import MAX_PHOTOS, evaluate_photo, evaluate_running, prepare_baseline
from .reference_store import (list_baselines, list_comparisons, load_baseline_representative, load_comparison,
                              load_comparison_summary, save_baseline, save_comparison)
from .video_processor import MAX_DURATION_S, MAX_INFERENCE_FRAMES, inspect_video

PHOTO_TYPES = ['jpg', 'jpeg', 'png', 'webp']
_ERRORS = (OSError, ValueError, RuntimeError, cv2.error)
_STATS_COLUMNS = dict(count='有効数', total_frames='総フレーム', mean='平均', min='最小',
                      max='最大', stddev='標準偏差', median='中央値')
_METRIC_LABELS = {
    'hip_relative_position': '腰の相対位置（脚長比）', 'pelvic_angle_deg': '骨盤マーカー角（°）',
    'trunk_angle_deg': '体幹前傾角（°）', 'quality_score': '検出品質（0〜1）',
    'comparison_hip_position': '走行時の腰の相対位置（脚長比）',
    'hip_displacement_percent': '基準からの腰の移動率（%）',
    'comparison_trunk_angle': '走行時の体幹前傾角（°）',
    'delta_trunk_angle': '基準からの体幹角度差（°）',
}


def _settings(key, baseline=None):
    st.caption('向きはEXIF補正後の表示で指定します。解剖学的な右・左は画像上の左右とは別です。')
    cols = st.columns(2)
    with cols[0]:
        facing = st.radio('身体が向く方向', ('right', 'left'), horizontal=True,
                          index=int(baseline is not None and baseline['facing'] == 'left'),
                          format_func=lambda v: '画面右' if v == 'right' else '画面左', key=f'{key}_facing')
    with cols[1]:
        if baseline:
            side = baseline['side']
            st.write(f"使用する解剖学的な側：被験者の{'左' if side == 'left' else '右'}側（基準に固定）")
        else:
            side = st.radio('カメラに近い解剖学的な側', ('left', 'right'), horizontal=True,
                            format_func=lambda v: '被験者の左' if v == 'left' else '被験者の右', key=f'{key}_side')
    full = st.checkbox('選択した身体側がカメラに近く、真横から全身が写っている', key=f'{key}_body')
    level = st.checkbox('水準器・基準線などでカメラの水平を確認した', key=f'{key}_level')
    matching = (st.checkbox('基準と比較で撮影角度・カメラの高さ・距離が概ね同じ', key=f'{key}_comparable')
                if baseline else False)
    with st.expander('検出品質と撮影条件の設定'):
        confidence = st.slider('ランドマーク信頼度のしきい値', .10, 1.0,
                               baseline['confidence'] if baseline else .50, .05, key=f'{key}_confidence')
        conditions = st.text_input('撮影条件の備考（カメラの高さ・距離など）', max_chars=300, key=f'{key}_conditions')
    return ReferenceSettings(facing=facing, side=side, confidence=confidence, full_body_confirmed=full,
                             level_confirmed=level, comparable_setup_confirmed=matching, conditions=conditions)


def _image_coordinates(upload, key):
    """Read pixel coordinates in the oriented image without requiring a custom browser component."""
    photo = decode_photo(upload.getvalue())
    h, w = photo.image.shape[:2]
    shrink = min(1, 1000 / max(w, h))
    pw, ph = max(1, round(w * shrink)), max(1, round(h * shrink))
    small = cv2.resize(photo.image, (pw, ph), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    fig = px.imshow(rgb, binary_string=True)
    dx, dy = w / pw, h / ph
    fig.update_traces(dx=dx, dy=dy, hovertemplate='X=%{x:.0f} px · Y=%{y:.0f} px<extra></extra>')
    fig.update_layout(height=480, margin=dict(t=12, b=20, l=25, r=20))
    fig.update_xaxes(range=[0, w], title='X (px)')
    fig.update_yaxes(range=[h, 0], title='Y (px)')
    st.plotly_chart(fig, key=f'{key}_pixel_guide')
    return w, h


def _photo_options(upload, key):
    """Return explicit manual markers and capture time, without deducing anatomy from MediaPipe."""
    with st.expander(f'撮影日時・骨盤マーカー：{upload.name}'):
        stamp = st.text_input('撮影日時（任意。空欄はEXIFを参照）', placeholder='2026-12-02T14:30:00+09:00',
                              key=f'{key}_stamp')
        if not st.checkbox('同じ身体側の実物の ASIS・PSIS マーカーを手動指定する', key=f'{key}_markers'):
            return None, stamp, True
        st.caption('補正後の画像の左上が原点。下図にカーソルを置いて、実際に貼付された目印の X/Y を入力してください。')
        w, h = _image_coordinates(upload, key)
        fields = st.columns(4)
        coords = [column.number_input(label, min_value=0, max_value=maximum - 1, value=None, step=1,
                                      key=f'{key}_{label}')
                  for column, label, maximum in zip(fields, ('ASIS X', 'ASIS Y', 'PSIS X', 'PSIS Y'), (w, h, w, h))]
        if any(value is None for value in coords):
            st.info('4つの座標を指定するか、マーカー指定をオフにしてください。')
            return None, stamp, False
        return {'asis': coords[:2], 'psis': coords[2:]}, stamp, True


def _display_warnings(warnings):
    for warning in warnings:
        st.warning(warning)


def _progress(label):
    bar = st.progress(0., text=label)
    return bar, lambda fraction: bar.progress(float(fraction), text=label)


def _register(root, participant, key, model):
    st.markdown('**A. 基準姿勢を登録**')
    st.caption('自然な立位で両足を接地。真横から全身が入るように撮影し、全写真の向き・身体側を揃えてください。')
    name = st.text_input('基準姿勢の名前（任意）', placeholder='例：普段の立位', max_chars=80, key=f'{key}_name')
    photos = st.file_uploader('基準写真（1〜8枚）', PHOTO_TYPES, accept_multiple_files=True,
                              key=f'{key}_uploads', max_upload_size=20)
    if len(photos) > MAX_PHOTOS:
        st.error(f'一度に選択できるのは{MAX_PHOTOS}枚までです。')
        photos = []
    if not photos:
        st.caption('基準写真を選択してください。保存済みの基準姿勢の再利用もできます。')
        return None
    settings = _settings(f"{key}_{'_'.join(photo.file_id for photo in photos)}")
    options = [_photo_options(upload, f'{key}_{upload.file_id}_{i}') for i, upload in enumerate(photos)]
    signature = (key, settings, tuple((p.file_id, marks, stamp) for p, (marks, stamp, _) in zip(photos, options)))
    pending_key = 'reference_pending'
    if st.button('基準写真を解析', key=f'{key}_analyze', disabled=not all(opt[2] for opt in options)):
        st.session_state.pop(pending_key, None)
        bar, progress = _progress('基準写真を解析中…')
        try:
            items = [(photo.getvalue(), marks, stamp) for photo, (marks, stamp, _) in zip(photos, options)]
            metadata, images, landmarks = prepare_baseline(items, settings, model, progress)
            # Upload widgets already hold the original bytes. Do not duplicate them in session state.
            st.session_state[pending_key] = signature, metadata, [ext for ext, _ in images], landmarks
        except _ERRORS as error:
            st.error(f'基準写真を解析できません: {error}')
        finally:
            bar.empty()
    pending = st.session_state.get(pending_key)
    if not pending or pending[0] != signature:
        return None
    _, metadata, extensions, landmarks = pending
    agg = metadata['aggregate']
    _display_warnings(metadata['warnings'])
    ix = agg['representative_index']
    decoded = decode_photo(photos[ix].getvalue())
    st.image(annotated_reference(decoded.image, metadata['samples'][ix], agg['hip_relative_position']),
             caption='解析済みの代表写真（保存前）', width=360)
    _metric_cards(agg)
    st.caption('元画像と元画像のEXIFを含めてこのPCに保存します。人物の許可を得た画像だけを使用してください。')
    if st.button('基準姿勢として保存', type='primary', key=f'{key}_save'):
        try:
            path = save_baseline(root, participant, metadata=metadata | {'name': name.strip()},
                                 images=[(ext, photo.getvalue()) for ext, photo in zip(extensions, photos)],
                                 landmarks=landmarks)
        except _ERRORS as error:
            st.error(f'基準姿勢を保存できません: {error}')
        else:
            st.session_state.pop(pending_key, None)
            st.success('基準姿勢を保存しました。他のセッションでも選べます。')
            return path.name
    return None


def _format(value, unit='', *, signed=False, decimals=2):
    return '未測定' if value is None else f"{value:{'+' if signed else ''}.{decimals}f}{unit}"


def _direction(value, positive, negative):
    return None if value is None else positive if value > 1e-9 else negative if value < -1e-9 else '変化なし'


def _metric_cards(aggregate):
    for column, title, key, unit in zip(st.columns(3), ('基準・腰の相対位置', '基準・体幹前傾角', '基準・骨盤マーカー角'),
                                      ('hip_relative_position', 'trunk_angle_deg', 'pelvic_angle_deg'), ('', '°', '°')):
        column.metric(title, _format(aggregate[key], unit, decimals=3 if not unit else 2))


def _stat_table(stats):
    rows = [{**row, 'metric': _METRIC_LABELS.get(row['metric'], row['metric'])} for row in stats]
    st.dataframe(pd.DataFrame(rows).rename(columns={'metric': '指標', **_STATS_COLUMNS}), hide_index=True)


def _compare_photo(root, session, baseline, key, model):
    st.markdown('**B. 静止画像との比較**')
    photo = st.file_uploader('比較写真', PHOTO_TYPES, key=f'{key}_upload', max_upload_size=20)
    if photo is None:
        return None
    photo_key = f'{key}_{photo.file_id}'
    settings = _settings(photo_key, baseline['settings'])
    posture = st.radio('比較写真の手動ラベル（解剖学的な判定ではありません）', ('N', 'A', 'P'), horizontal=True,
                       key=f'{photo_key}_posture')
    markers, stamp, ready = _photo_options(photo, photo_key)
    st.caption('比較写真の元画像（EXIFの撮影日時や位置情報を含む場合があります）をこのPCに保存します。本人の許可を得た写真だけを使用してください。')
    if not st.button('比較写真を解析して保存', type='primary', disabled=not ready, key=f'{key}_analyze'):
        return None
    bar, progress = _progress('比較写真を解析中…')
    try:
        metadata, summary, frames, landmarks, image = evaluate_photo(
            baseline, (photo.getvalue(), markers, stamp), settings, posture, model, progress)
        path = save_comparison(root, session['session_id'], baseline['baseline_id'], metadata=metadata,
                               summary=summary, frames=frames, landmarks=landmarks, image=image)
    except _ERRORS as error:
        st.error(f'比較写真を解析・保存できません: {error}')
        return None
    finally:
        bar.empty()
    st.success('比較写真と結果を保存しました。')
    return path


def _compare_video(root, session, baseline, key, model, stage_videos):
    st.markdown('**C. ランニング動画との比較**')
    st.caption('走行動作に伴う自然な変化を含みます。各フレームを静止姿勢の N・A・P に分類しません。')
    video = st.file_uploader('走行動画（MP4 / MOV）', ['mp4', 'mov'], key=f'{key}_upload')
    if video is None:
        return None
    try:
        cached = st.session_state.get('reference_video_probe')
        if cached is not None and cached[0] == video.file_id:
            info = cached[1]
        else:
            with stage_videos({'run': video}) as paths:
                info = inspect_video(paths['run'])
            st.session_state['reference_video_probe'] = video.file_id, info
    except _ERRORS as error:
        st.error(f'動画を読み込めません: {error}。MP4（H.264、固定FPS）に変換してください。')
        return None
    if info.duration_s > MAX_DURATION_S:
        st.error(f'動画が長すぎます。{MAX_DURATION_S}秒以内に切り出してください。')
        return None
    settings = _settings(f'{key}_{video.file_id}', baseline['settings'])
    st.video(video, format='video/quicktime' if video.name.lower().endswith('.mov') else 'video/mp4')
    st.caption(f'{info.fps:.3g} FPS · {info.width} × {info.height} px · 約 {info.duration_s:.3f} 秒。最大{MAX_INFERENCE_FRAMES}解析フレーム。')
    interval = st.slider('解析する区間（秒）', 0., info.duration_s, (0., min(30., info.duration_s)),
                         step=min(.01, info.duration_s / 10), format='%.3f', key=f'{key}_interval_{video.file_id}')
    if not st.button('走行動画を解析して保存', type='primary', key=f'{key}_analyze'):
        return None
    bar, progress = _progress('走行動画を解析中…')
    try:
        with stage_videos({'run': video}) as paths:
            metadata, summary, frames, landmarks = evaluate_running(baseline, paths['run'], settings, interval, model, progress)
        path = save_comparison(root, session['session_id'], baseline['baseline_id'], metadata=metadata,
                               summary=summary, frames=frames, landmarks=landmarks)
    except _ERRORS as error:
        st.error(f'走行動画を解析・保存できません: {error}。区間を短くするか、固定FPSのMP4を試してください。')
        return None
    finally:
        bar.empty()
    st.success('走行データを保存しました。元動画は保存しません。')
    return path


def _photo_result(saved, baseline_image, representative, aggregate, key):
    row, = saved['summary']
    sample = saved['metadata']['sample']
    comparison = decode_photo(saved['image']).image
    left, right = st.columns(2)
    show_skeleton = st.checkbox('スケルトンを表示', True, key=f'{key}_bones')
    reference_r = aggregate['hip_relative_position']
    for column, image, pose, label in ((left, baseline_image, representative, '基準・代表写真'),
                                       (right, comparison, sample, f"比較・{row['posture']}（手動ラベル）")):
        column.image(annotated_reference(image, pose, reference_r) if show_skeleton else cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                     caption=label, width='stretch')
    st.caption('複数枚の基準値は写真ごとの測定値の中央値です。代表写真の骨格は実際の1枚を示します。')
    hip, trunk, pelvic = st.columns(3)
    hip.metric('腰の前後位置の差（脚長比）', _format(row['hip_displacement_percent'], '%', signed=True),
               help='足部に対する正規化位置の差。正値は前方、負値は後方。実距離や骨盤角度ではありません。')
    trunk.metric('体幹前傾角の差', _format(row['delta_trunk_angle'], '°', signed=True))
    pelvic.metric('ASIS・PSIS マーカー角の差（2D）', _format(row['delta_pelvic_angle'], '°', signed=True))
    for column, title, baseline_value, comparison_value, delta, unit, directions in (
            (hip, '腰の相対位置', row['baseline_hip_position'], row['comparison_hip_position'],
             row['hip_displacement_percent'], '', ('前方', '後方')),
            (trunk, '体幹角', row['baseline_trunk_angle'], row['comparison_trunk_angle'],
             row['delta_trunk_angle'], '°', ('前傾方向', '後傾方向')),
            (pelvic, 'マーカー角', row['baseline_pelvic_angle'], row['comparison_pelvic_angle'],
             row['delta_pelvic_angle'], '°', ('前傾方向（2D）', '後傾方向（2D）'))):
        column.caption(f'{title}：基準 {_format(baseline_value, unit, decimals=3 if not unit else 2)} · '
                       f'比較 {_format(comparison_value, unit, decimals=3 if not unit else 2)}')
        direction = _direction(delta, *directions)
        if direction:
            column.caption(direction)
    st.caption(f"検出品質：{row['quality_score']:.2f} / 1 · 6点の検出スコアと欠損からの目安。測定精度の確率ではありません。")
    st.plotly_chart(angle_figure(row), key=f'{key}_angles')
    st.markdown('**重ね合わせ：基準（青）／比較（赤）**')
    st.caption('前方を右に統一し、足部を原点として推定脚長で正規化します。骨格を回転させて姿勢差を消す処理は行いません。')
    show_images = st.checkbox('重ね合わせ画像を表示', True, key=f'{key}_pixels')
    opacity = st.slider('基準画像の不透明度', 0., 1., .35, .05, key=f'{key}_opacity')
    st.plotly_chart(overlay_figure(baseline_image, representative, comparison, sample, opacity=opacity,
                                  show_images=show_images, show_skeleton=show_skeleton,
                                  baseline_r=reference_r), key=f'{key}_overlay')


def _run_result(saved, key):
    metadata, frames = saved['metadata'], saved['frames']
    row, = saved['summary']
    st.caption('走行中の各フレームを足部で合わせた相対量です。足の接地や歩・走行の位相は判定していません。')
    st.caption(f"姿勢検出率：{metadata['pose_detection_rate']:.1%}。有効数が異なる指標は別々に集計しています。")
    _stat_table(metadata['statistics'])
    st.plotly_chart(running_figure(frames, 'hip_displacement_percent', 0.), key=f'{key}_run_hip')
    metric = st.radio('体幹の時系列表示', ('comparison_trunk_angle', 'delta_trunk_angle'), horizontal=True,
                      format_func=_METRIC_LABELS.__getitem__, key=f'{key}_run_trunk_mode')
    st.plotly_chart(running_figure(frames, metric, row['baseline_trunk_angle'] if metric == 'comparison_trunk_angle' else 0.),
                    key=f'{key}_run_trunk')
    st.caption('破線は基準。欠損は補間しません。動画の骨盤マーカー角は未測定です。')


def _results(root, session, baseline, baseline_image, representative, key, new_path):
    paths = list_comparisons(root, session['session_id'], baseline['baseline_id'])
    if not paths:
        return
    st.markdown('**保存済みの比較結果（このセッション／基準）**')
    if new_path:
        st.session_state[f'{key}_run'] = new_path
    path = st.selectbox('保存した比較を表示', paths, key=f'{key}_run', format_func=lambda p: p.name)
    saved = load_comparison(path)
    _display_warnings(saved['metadata']['warnings'])
    if saved['metadata']['image_type'] == 'photo':
        _photo_result(saved, baseline_image, representative, baseline['aggregate'], key)
    else:
        _run_result(saved, key)
    with st.expander('エクスポート（この比較）'):
        for name in ('comparison_summary.csv', 'comparison_frames.csv', 'landmarks.csv', 'comparison_metadata.json'):
            st.download_button(name, (path / name).read_bytes(), name,
                               mime='application/json' if name.endswith('.json') else 'text/csv',
                               key=f'{key}_{name}', on_click='ignore')
    if st.checkbox('手動ラベル N・A・P の棒グラフを表示', key=f'{key}_nap'):
        rows = []
        for other in reversed(paths):
            kind, summary = ((saved['metadata']['image_type'], saved['summary']) if other == path
                             else load_comparison_summary(other))
            if kind == 'photo':
                rows.extend(summary)
        if rows:
            st.caption('同じ基準とセッションに保存された各写真を1本ずつ表示します。欠損は空欄です。')
            choice = st.selectbox('N・A・P の棒グラフ指標', ('hip_displacement_percent', 'comparison_trunk_angle'),
                                  format_func=_METRIC_LABELS.__getitem__, key=f'{key}_nap_metric')
            st.plotly_chart(posture_figure(rows, choice), key=f'{key}_nap_chart')
        else:
            st.info('N・A・P を手動指定した比較写真を保存してください。')


def reference_page(root, session, model, stage_videos):
    st.subheader('基準姿勢との比較')
    st.caption('腰の前後位置と体幹角は、骨盤の解剖学的な前傾角ではありません。骨盤角の表示は手動マーカーによる2D投影値に限ります。')
    if session is None:
        st.info('「プロジェクト管理」で匿名のセッションを作成し、サイドバーで被験者・セッションを選んでください。')
        return
    participant = session['participant_id']
    st.write(f"対象：**{participant}** · {session['measurement_date']}（サイドバーで変更）")
    key = f"reference_{session['session_id']}"
    mode = st.radio('操作', ('基準姿勢の登録', '静止画像との比較', 'ランニング動画との比較'),
                    horizontal=True, key=f'{key}_mode')
    if mode == '基準姿勢の登録':
        new_baseline = _register(root, participant, f'{key}_register', model)
        if new_baseline:
            st.session_state[f'{key}_baseline'] = new_baseline
    baselines = {item['baseline_id']: item for item in list_baselines(root, participant)}
    if not baselines:
        st.info('保存された基準姿勢がありません。比較前に基準姿勢を登録してください。')
        return
    baseline_id = st.selectbox('使用する基準姿勢（この被験者）', list(baselines), key=f'{key}_baseline',
                               format_func=lambda b: f"{baselines[b].get('name') or '基準姿勢'} · {b}")
    baseline, image = load_baseline_representative(root, participant, baseline_id)
    aggregate = baseline['aggregate']
    index = aggregate['representative_index']
    representative = baseline['samples'][index]
    baseline_image = decode_photo(image).image
    _metric_cards(aggregate)
    with st.expander('選択した基準の代表画像・品質・ばらつき'):
        st.image(annotated_reference(baseline_image, representative, aggregate['hip_relative_position']),
                 width=360, caption=f"有効な代表写真 · 撮影日時 {representative['captured_at'] or '不明'}")
        _display_warnings(baseline['warnings'])
        _stat_table([dict(metric=metric, **values) for metric, values in aggregate['stats'].items()])
        st.caption(f"画像 {aggregate['sample_count']} 枚 · 体幹角と腰の相対位置は有効値の中央値。")
    compare_key = f'{key}_{baseline_id}'
    new_path = None
    if mode == '静止画像との比較':
        new_path = _compare_photo(root, session, baseline, f'{compare_key}_photo', model)
    elif mode == 'ランニング動画との比較':
        new_path = _compare_video(root, session, baseline, f'{compare_key}_video', model, stage_videos)
    _results(root, session, baseline, baseline_image, representative, compare_key, new_path)
