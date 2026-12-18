"""Optional workspace: all CUDA/PyTorch/MMPose imports remain in motion_worker."""
import hashlib
import json

import streamlit as st

from .motion_job import MotionJob
from .motion_view import export_3d, figure, TITLE, VIEWS
from .model_tabs import show_saved


@st.fragment(run_every=2)
def _monitor(slot):
    job = st.session_state.get(slot)
    if job is None:
        return
    if not job.thread.is_alive():
        st.rerun()
    st.info(job.status)
    if st.button('3D 推論をキャンセル', key=slot+'cancel'):
        job.cancel.set()
        st.caption('停止処理中')


def motion_page(root, sid, key, stage, inputs):
    st.subheader(TITLE + ' · MotionBERT')
    st.caption('MMPose RTMPose-s COCO17 → H36M 17点 → DSTFormer FT（最大243フレーム）。'
               '全身を大きく写した1人だけの動画を使用してください。まず5秒で確認してください。')
    st.warning('精度未検証。隠れた部位は AI 推定を含み、視点で誤差が変わります。奥行き精度は限定的で、'
               '絶対位置・実寸は保証されません。骨盤前後傾角の直接測定や全身重心の実測ではありません。')
    slot = 'active_motion_job'
    job = st.session_state.get(slot)
    busy = job is not None and job.thread.is_alive()
    if busy:
        _monitor(slot)
    elif job is not None:
        st.session_state.pop(slot)
        if job.error:
            st.error(f'3D 失敗: {job.error}。2D は引き続き利用できます。')
        else:
            st.session_state['motion_cache'] = (job.tag, job.result)
    source = inputs(sid, key)
    if not source:
        return
    uploads, interval, speed, origin = source
    device = st.selectbox('3D 専用環境のデバイス', ['cpu','cuda'], key=key+'device')
    mirrored = st.checkbox('3D 入力は鏡像（推論前に戻す）', key=key+'mirror')
    ids = {c:u.file_id for c,u in uploads.items()}
    tag = hashlib.sha256(json.dumps([sid, ids, interval, speed, device, mirrored, origin]).encode()).hexdigest()
    if st.button('3D 推論実行', disabled=busy, key=key+'run', type='primary'):
        st.session_state.pop('motion_cache',None)
        st.session_state.pop(tag+'saved', None)
        st.session_state[slot] = MotionJob(tag, uploads, interval, device, mirrored, speed, origin)
        st.rerun()
    cached = st.session_state.get('motion_cache')
    if not cached or cached[0] != tag:
        return
    data = cached[1]
    st.caption('X=画像右、Y=奥、Z=上（鏡像補正後、ルート相対・モデル単位）。視点はカメラ基準で身体正面ではありません。')
    for c,rows in data['trials'].items():
        for message in data['plans'][c]['warnings']:
            st.warning(message)
        valid = sum(r['xyz'] is not None for r in rows)
        st.write(f'{c} · 3D 出力 {valid}/{len(rows)} フレーム')
        if not valid:
            st.warning('有効フレームなし。全身を大きく写した動画を使用してください。')
    with st.expander('モデル・依存バージョン'):
        st.json(data['packages'])
        st.json(data['models'])
    c = st.selectbox('3D 表示条件', list(data['trials']), key=tag+'condition')
    view = st.radio('3D 視点', list(VIEWS), horizontal=True, key=tag+'view')
    count = len(data['trials'][c])
    i = st.slider('3D フレーム', 0, count-1, key=tag+'frame'+c) if count>1 else 0
    st.plotly_chart(figure(data,c,i,view), key=f'{tag}_{c}_{view}_{i}', config={'scrollZoom':True})
    st.caption('ドラッグで回転。再生速度はブラウザー依存。MP4 は上の固定視点・元 FPS で保存します。')
    movies = st.checkbox('3D MP4 も生成（骨格・元映像併記・3条件時は並列）', key=tag+'movies')
    if st.button('3D CSV・設定を保存', key=tag+'save'):
        with stage(uploads if movies else {}) as paths:
            st.session_state[tag+'saved'] = export_3d(root,sid,data,view,paths)
    if tag+'saved' in st.session_state:
        show_saved(st.session_state[tag+'saved'],tag)
