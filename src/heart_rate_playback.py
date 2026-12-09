"""Local video playback with a cursor that follows the synchronized frame table."""
from base64 import b64encode
from bisect import bisect_left
from html import escape
import json
import math

import streamlit as st

MAX_EMBED_BYTES = 20 * 1024 * 1024


def _bpm(frame):
    value = frame.get('heart_rate_bpm')
    return value if isinstance(value, (float, int)) and math.isfinite(value) else None


def frame_at(rows, seconds):
    times = [r['video_timestamp_ms'] for r in rows]
    target = seconds * 1000
    if not times or not times[0] <= target <= times[-1]:
        return None
    i = bisect_left(times, target)
    if i and target - times[i-1] <= times[i] - target:
        i -= 1
    return rows[i]


def playback(upload, rows, key):
    times = [[r['video_timestamp_ms'], _bpm(r)] for r in rows]
    if not times:
        return
    if upload.size > MAX_EMBED_BYTES:
        st.caption('20 MiBを超えるため、ブラウザーのプレーヤーとは連動しません。直下の時刻指定で対応値を確認できます。')
        st.video(upload, format='video/quicktime' if upload.name.lower().endswith('.mov') else 'video/mp4')
    else:
        # No external traffic: the player and data are embedded in the same local iframe.
        with upload.getbuffer() as data:
            media = b64encode(data).decode('ascii')
        content_type = 'video/quicktime' if upload.name.lower().endswith('.mov') else 'video/mp4'
        # Only finite numbers/null and a fixed MIME type enter the generated HTML.
        payload = json.dumps(times, allow_nan=False, separators=(',', ':'))
        source = escape(f'data:{content_type};base64,{media}', quote=True)
        wall = f'''<!doctype html><meta charset="utf-8"><style>
body{{font:16px system-ui;margin:0;padding:.4rem;color:#e9edf5;background:#151923}} video{{height:325px;max-width:100%;width:100%}}
output{{display:block;padding:.5rem}} </style>
<video controls playsinline id="player" preload="metadata" src="{source}"></video>
<output id="readout" aria-live="off">対応心拍: —</output><div id="status"></div>
<script>
const values={payload}, v=document.getElementById('player'), out=document.getElementById('readout');
function update() {{
 const t = v.currentTime * 1000; let lo=0,hi=values.length;
 if(t<values[0][0] || t>values.at(-1)[0]) {{out.textContent=v.currentTime.toFixed(3)+' 秒 · 対応心拍: —';return;}}
 while(lo<hi){{const mid=(lo+hi)>>1;if(values[mid][0]<t)lo=mid+1;else hi=mid;}}
 if(lo>0 && t-values[lo-1][0]<=values[lo][0]-t)lo--;
 const bpm=values[lo][1];out.textContent=v.currentTime.toFixed(3)+' 秒 · 対応心拍: '+(bpm===null?'—':bpm+' BPM');
}}
for (const name of ['timeupdate','seeked','loadedmetadata']) v.addEventListener(name,update);
v.addEventListener('error',()=>document.getElementById('status').textContent='このブラウザーで再生できません。H.264 MP4 または下の手動時刻指定を使用してください。');
update();
</script>'''
        st.iframe(wall, height=395, alt='走行動画と対応心拍のプレーヤー')
    # This view also works when the browser does not support the clip's codec.
    st.caption('表示は対応付けた観測値であり、補間値ではありません。解析区間外・欠損では表示しません。')
    lo, hi = times[0][0] / 1000, times[-1][0] / 1000
    cursor = st.slider('解析フレームの時刻を確認（秒）', lo, hi, lo, step=min(.01, (hi-lo)/10),
                       format='%.3f', key=f'{key}_cursor') if lo < hi else lo
    frame = frame_at(rows, cursor)
    bpm = _bpm(frame) if frame else None
    st.metric('指定時刻の対応心拍数', '—' if bpm is None else f'{bpm:g} BPM')
