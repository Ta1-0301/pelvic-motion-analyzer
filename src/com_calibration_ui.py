"""Two image clicks in the browser; return coordinates in original decoded pixels."""
from base64 import b64encode

import cv2
import streamlit as st

from .vertical_oscillation import Calibration

_picker = st.components.v2.component(
    'com-scale-points',
    html='<canvas aria-label="校正点を画像上で2点選択"></canvas><br><button type="button">校正点を消去</button>',
    css='canvas { width: min(100%, 720px); height: auto; cursor: crosshair; } button { cursor: pointer; }',
    js="""
export default ({parentElement, data, setStateValue}) => {
    const canvas = parentElement.querySelector('canvas');
    const reset = parentElement.querySelector('button');
    const ctx = canvas.getContext('2d');
    const img = new Image();
    let points = data.points || [];
    const paint = () => {
        if (!img.complete || !img.naturalWidth) return;
        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
        ctx.strokeStyle = ctx.fillStyle = '#f6ed38';
        ctx.lineWidth = 2;
        if (points.length === 2) {
            ctx.beginPath();
            ctx.moveTo(points[0][0] * canvas.width / data.width, points[0][1] * canvas.height / data.height);
            ctx.lineTo(points[1][0] * canvas.width / data.width, points[1][1] * canvas.height / data.height);
            ctx.stroke();
        }
        for (const [index, [x, y]] of points.entries()) {
            const sx = x * canvas.width / data.width, sy = y * canvas.height / data.height;
            ctx.beginPath();
            ctx.arc(sx, sy, 5, 0, 2 * Math.PI);
            ctx.fill();
            if (data.labels?.[index]) {
                ctx.font = 'bold 14px sans-serif';
                ctx.fillText(data.labels[index], Math.max(0, Math.min(sx + 7, canvas.width - 42)), Math.max(14, sy - 6));
            }
        }
    };
    img.onload = () => { canvas.width = img.naturalWidth; canvas.height = img.naturalHeight; paint(); };
    img.src = data.image;
    canvas.onclick = (e) => {
        const box = canvas.getBoundingClientRect();
        const x = Math.max(0, Math.min(data.width - 1, (e.clientX - box.left) * data.width / box.width));
        const y = Math.max(0, Math.min(data.height - 1, (e.clientY - box.top) * data.height / box.height));
        points = points.length >= 2 ? [[x, y]] : [...points, [x, y]];
        paint();
        setStateValue('points', points);
    };
    reset.onclick = () => { points = []; paint(); setStateValue('points', points); };
    return () => { canvas.onclick = reset.onclick = img.onload = null; };
};
""")


def image_point_picker(image, key, labels=None):
    """Return up to two ordered clicks as pixels in the original decoded image."""
    h, w = image.shape[:2]
    scale = min(1., 720 / max(w, h))
    small = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode('.jpg', small)
    if not ok:
        raise ValueError('校正画像を表示できません。')
    state = st.session_state.get(key)
    existing = state.get('points', []) if state is not None else []
    result = _picker(data=dict(image='data:image/jpeg;base64,' + b64encode(encoded).decode(), width=w, height=h,
                               points=existing, labels=labels), default=dict(points=[]), key=key, on_points_change=lambda: None)
    return result.points or []


def calibration_picker(image, frame_id, key):
    points = image_point_picker(image, key)
    h, w = image.shape[:2]
    length = st.number_input('既知の実距離（m）', min_value=.001, max_value=20., value=None, step=.01,
                             format='%.3f', key=f'{key}_length')
    if len(points) != 2 or length is None:
        st.info('既知物の両端をクリックし、実距離を入力してください。校正なしの場合はチェックを外します。')
        return None
    calibration = Calibration(tuple(points[0]), tuple(points[1]), length, w, h, frame_id)
    st.caption(f'{calibration.pixel_length:.2f} px → {length:.3f} m · {calibration.scale:.7f} m/px')
    return calibration
