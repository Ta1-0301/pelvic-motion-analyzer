"""Streamlit entry points. Expensive work is explicit; display options never invalidate inference."""
from hashlib import sha256
import json

import math
import plotly.graph_objects as go
import streamlit as st

from .anthropometric_model import MODELS
from .com_calibration_ui import image_point_picker
from .model_analysis import analyze, clip_plan, condition_summary, coordinates, evaluate, METRICS, paired_summary
from .model_engines import MP, RT, MODES, cuda_status
from .model_export import export_2d
from .model_replay import rerender, runs
from .model_video import Display, matched, model_pane
from .reference_images import decode_photo
from .reference_store import list_baselines, load_baseline_representative
from .video_processor import fetch_frame


def measurement_options(root, session, stage):
    sid = session['session_id']
    name = st.selectbox('姿勢推定モデル', [MP, RT], key='engine_' + sid)
    if name == MP and not st.checkbox('共通フォーム指標・解析動画を使う（単独または N/A/P）', key='common_' + sid):
        st.caption('従来の MediaPipe 解析 · 2モデルの同時推論は「モデル比較」へ')
        return False
    workspace(root, session, stage, name)
    return True


def _inputs(sid, key):
    scope = st.selectbox('指示条件', ['N', 'A', 'P', 'NAP'], key=key+'group',
                         format_func=lambda c: 'N/A/P 別動画の同時比較' if c == 'NAP' else c)
    uploads = {}
    for c in scope:
        slot = f'model_clip_{sid}_{c}'
        stored = st.session_state.get(slot)
        legacy = st.session_state.get(f'upload_{sid}_{c}')
        choices = {'新規アップロード': None}
        if legacy is not None:
            choices['動画と測定の入力'] = legacy
        if stored is not None:
            choices['直近の共通入力'] = stored
        choice = st.selectbox(f'{c} 入力元', list(reversed(choices)), key=key+c+'source')
        clip = choices[choice]
        if clip is None:
            clip = st.file_uploader(f'{c} 解析用動画 (MP4 / MOV)', ['mp4', 'mov'], key=key+c+'file')
        if clip is not None:
            uploads[c] = clip
            st.caption(f'{c} · {clip.size / 1e6:.2f} MB · ID {clip.file_id[:8]}')
    if len(uploads) != len(scope):
        return None
    origin = st.selectbox('動画の由来（選択した条件に共通）', ['demo', 'research', 'synthetic'],
                          format_func={'demo':'動作確認用デモ', 'research':'研究用の撮影動画',
                                       'synthetic':'合成・モック'}.get, key=key+'origin')
    a, b = st.columns(2)
    start = a.number_input('区間開始 (s)', 0., 300., 0., key=key+'start')
    length = b.number_input('区間長 (s)', .01, 30., 5., key=key+'length')
    speed = st.number_input('走行速度 (km/h)', min_value=.01, value=None, key=key+'speed')
    if scope == 'NAP':
        st.caption('経過時刻で揃えます。走行周期の位相は揃いません。周期別解析は「重心動態解析」を参照。')
        if not speed or not st.checkbox('同じ速度・固定画角・距離・解像度・向きで別撮影した', key=key+str([u.file_id for u in uploads.values()])):
            return None
    if st.button('この動画を他のモデルタブでも使う', key=key+'reuse'):
        for c, u in uploads.items():
            st.session_state[f'model_clip_{sid}_{c}'] = u
        st.success('「直近の共通入力」に登録しました。別タブで条件・由来・区間を再確認してください。')
    return uploads, (start, start+length), speed, origin


def _options(root, session, key, names):
    mode, device = 'balanced', 'cpu'
    if RT in names:
        mode = st.selectbox('RTMPoseモデル', MODES, format_func=str.title, key=key+'mode')
        gpu, msg = cuda_status()
        device = st.selectbox('実行デバイス', ['cpu', 'cuda'] if gpu else ['cpu'], format_func=str.upper, key=key+'device')
        st.caption(msg)
    a, b = st.columns(2)
    side = a.selectbox('カメラ側の身体', ['left', 'right'], key=key+'side')
    facing = b.selectbox('元動画の進行方向', ['right', 'left'], key=key+'facing')
    mirrored = st.checkbox('入力は鏡像（推論前に戻す）', key=key+'mirror')
    threshold = st.slider('信頼度下限', .1, .95, .5, .05, key=key+'threshold')
    body = None
    if MP in names:
        body = st.selectbox('MediaPipe のみ：推定 COM 追加出力 (px)', [None, *MODELS], key=key+'com')
    pid = session['participant_id']
    ids = [x['baseline_id'] for x in list_baselines(root, pid)]
    baseline = st.selectbox('基準画像を同じモデルで再解析（任意）', [None, *ids], key=key+'ref')
    photo = None
    if baseline:
        _, photo = load_baseline_representative(root, pid, baseline)
        st.image(photo, width=200)
        if not st.checkbox('基準と動画の側・向き・鏡像設定が同じ', key=key+baseline):
            return None, None
    return dict(mode=mode, device=device, side=side, facing=facing, mirrored=mirrored, threshold=threshold,
                body_model=body, baseline_id=baseline, baseline_hash=sha256(photo).hexdigest() if photo else None), photo


def workspace(root, session, stage, kind):
    if not session:
        st.info('プロジェクト管理でセッションを作成してください。')
        return
    sid = session['session_id']
    key = f'{sid}_{kind}_'
    try:
        if kind == '3d':
            from .motion_tab import motion_page
            motion_page(root, sid, key, stage, _inputs)
            return
        names = (MP, RT) if kind == 'both' else (kind,)
        st.subheader(' / '.join(names) + ' · 側面フォーム')
        st.caption('固定カメラ・全身1人。N/A/P は指示条件であり解剖学的な骨盤前後傾ではありません。')
        options, photo = _options(root, session, key, names)
        source = _inputs(sid, key)
        if source is None or options is None:
            return
        uploads, interval, speed, origin = source
        options.update(speed_kmh=speed, origin=origin)
        ids = {c: u.file_id for c, u in uploads.items()}
        if st.checkbox('保存済み CSV から再描画（推論なし）', key=key+'replay'):
            choices = {p.name: meta for p, meta in runs(root, sid, names, uploads)}
            if not choices:
                st.info('このセッション・モデル・条件の保存結果はありません。')
                return
            selected = st.selectbox('保存済み 2D 解析', list(choices), key=key+'prior')
            st.caption('上の推論設定・区間は使いません。保存時と同一の動画が必要です。')
            for c, info in choices[selected]['trials'].items():
                st.write(c, info['plan']['interval'], info['settings'])
            prior = sha256(json.dumps([key, ids, selected]).encode()).hexdigest()
            display = _display(prior)
            if st.button('CSV から H.264 を再生成', key=prior+'render'):
                with stage(uploads) as paths:
                    st.session_state[prior+'saved'] = rerender(root, sid, selected, paths, names, display)
            if prior+'saved' in st.session_state:
                show_saved(st.session_state[prior+'saved'], prior)
            return
        tag = sha256(json.dumps([key, ids, interval, options]).encode()).hexdigest()
        if st.button('2D 推論実行', key=key+'run', type='primary'):
            st.session_state.pop(key+'cache', None)
            st.session_state.pop(tag+'saved', None)
            with stage(uploads) as paths:
                try:
                    plans = {c: clip_plan(p, interval, require_constant_rate=len(paths) == 3)
                             for c, p in paths.items()}
                    if len(paths) == 3:
                        matched(plans)
                except ValueError as exc:
                    st.error(f'動画の読み込み・時刻確認で停止しました（推論開始前）: {exc}')
                    if 'CFR' in str(exc):
                        st.info('N/A/P 同時比較は固定 FPS が必要です。単独の 2D 解析でも時刻の欠落・逆行がある場合は、元動画を残して固定 FPS のコピーを作成してください。')
                    return
                ref = decode_photo(photo).image if photo else None
                trials = {}
                for c, p in paths.items():
                    bar = st.progress(0., text=f'{c} · モデル初期化 / 推論')
                    trials[c] = analyze(p, plans[c], options, names, ref, bar.progress)
                    bar.empty()
            st.session_state[key+'cache'] = tag, trials, {c: {} for c in trials}
        cached = st.session_state.get(key+'cache')
        if cached and cached[0] == tag:
            _review(root, sid, tag, stage, uploads, *cached[1:])
        elif cached:
            st.info('入力または解析設定が変わりました。再推論してください。')
    except Exception as exc:
        st.error(f'{kind} の処理失敗: {type(exc).__name__}: {exc}')


def show_saved(saved, key):
    dest, movies = saved
    st.success(f'保存先: {dest}')
    if movies:
        selected = st.selectbox('保存した MP4', movies, format_func=lambda p: str(p.relative_to(dest)), key=key+'movie')
        st.video(str(selected))


def _display(tag):
    labels = ['骨格', '腰中点', '軌跡', '角度', '数値パネル']
    return Display(*(col.checkbox(label, True, key=tag+label) for col, label in zip(st.columns(5), labels)))


def _review(root, sid, tag, stage, uploads, trials, labels):
    st.subheader('数値比較')
    st.caption('有効フレーム平均・有効数 n / 腰中点の区間レンジ (px) / 時間 (ms)。信頼度の尺度はモデルごとに異なります。')
    st.caption('missing_rate は共通14点がすべて無効なフレームの割合。腰中点は全身 COM ではなく、上下動は未校正の画像上の変位です。')
    st.dataframe(condition_summary(trials))
    if len(trials) == 3:
        st.caption('vs_N は各モデル内の条件差（対象 − N）。腰の位置差は足首基準比の差 ×100。')
    if len(next(iter(trials.values())).models) == 2:
        st.caption('両モデルで同時に有効なフレームだけの比較。平均絶対差は精度ではありません。')
        st.dataframe([dict(condition=c, **r) for c, t in trials.items() for r in paired_summary(t)])
    metric = st.selectbox('グラフ比較', METRICS, key=tag+'metric')
    fig = go.Figure()
    for c, trial in trials.items():
        for w in trial.plan['warnings']:
            st.warning(w)
        for name, rows in trial.rows.items():
            fig.add_scatter(x=[r['timestamp_ms']/1000 for r in rows], y=[r[metric] for r in rows],
                            mode='lines', name=f'{c} {name}', connectgaps=False)
            if not any(r['valid'] for r in rows):
                st.warning(f"{c} {name} 有効検出なし: {rows[0]['error']}")
    fig.update_layout(xaxis_title='動画時刻 (s)', yaxis_title=metric)
    st.plotly_chart(fig, key=tag+'chart')
    c = st.selectbox('フレーム確認', list(trials), key=tag+'review')
    trial = trials[c]
    # Streamlit's HTML player truncates to seconds; frame inspection below uses exact IDs.
    start, end = trial.plan['interval']
    st.caption('元動画プレビュー（秒単位）。正確な区間は下のフレームと書き出し動画で確認。')
    st.video(uploads[c].getvalue(), start_time=math.floor(start), end_time=math.ceil(end))
    with st.expander('モデル・基準（同一モデル内の差のみ）'):
        st.json(trial.models)
        for name, ref in trial.references.items():
            st.write(name, {k: v for k, v in ref.items() if k != 'raw'})
    display = _display(tag)
    frames = trial.plan['frames']
    i = st.slider('区間内フレーム', 0, len(frames)-1, key=tag+'index'+c) if len(frames)>1 else 0
    with stage({c: uploads[c]}) as paths:
        image = fetch_frame(paths[c], frames[i][0])
    st.dataframe([rows[i] for rows in trial.rows.values()])
    for col, name in zip(st.columns(len(trial.models)), trial.models):
        col.image(model_pane(image, trial, name, i, display, c), channels='BGR', caption=name)
    st.dataframe(list(coordinates(trial, i)))
    st.caption('一致度だけでは精度を判断できません。手動参照も測定者による誤差を含みます。')
    if st.checkbox('手動参照を設定', key=tag+'manual'):
        joint = st.selectbox('参照関節', [s+'_'+j for s in ('left', 'right') for j in ('shoulder','hip','knee','ankle')], key=tag+'joint')
        st.caption('元フレームをクリックし、最後の点を登録。再登録で更新できます。')
        points = image_point_picker(image, tag+c+str(i)+joint)
        if st.button('参照点を登録', disabled=not points, key=tag+'set'):
            labels[c][i, joint] = points[-1]
        if st.button('この参照点を解除', key=tag+'unset'):
            labels[c].pop((i, joint), None)
    errors, averages = evaluate(trial, labels[c])
    if not averages:
        st.info('精度未検証')
    else:
        st.caption('手動点のみ · Normalized Error = Pixel Error / 画像対角長')
        st.dataframe(averages)
        st.dataframe(errors)
    movies = st.checkbox('H.264 動画も生成（元区間・解析・比較）', key=tag+'mp4')
    if st.button('モデル別 CSV・設定を保存', key=tag+'save'):
        with stage(uploads if movies else {}) as paths:
            st.session_state[tag+'saved'] = export_2d(root, sid, trials, labels, display, paths)
    if tag+'saved' in st.session_state:
        show_saved(st.session_state[tag+'saved'], tag)
