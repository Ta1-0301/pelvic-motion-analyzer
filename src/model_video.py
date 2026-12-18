"""Replay only: synchronous H.264 exports from saved analysis rows, no model dependencies."""
from contextlib import ExitStack, closing
from dataclasses import dataclass
from fractions import Fraction
import math
import subprocess
import tempfile

import cv2
import numpy as np

from .model_engines import MP, RT, MAP, digest
from .video_processor import replay_frames

WHITE = (242, 240, 228)
MINT = (185, 232, 83)
GOLD = (65, 200, 254)
FOLDERS = {MP: 'mediapipe', RT: 'rtmpose'}
EDGES = [('left_shoulder', 'right_shoulder'), ('left_hip', 'right_hip')]
for side in ('left_', 'right_'):
    EDGES.extend((side + a, side + b) for a, b in (
        ('wrist', 'elbow'), ('elbow', 'shoulder'), ('shoulder', 'hip'), ('hip', 'knee'),
        ('knee', 'ankle'), ('ankle', 'heel'), ('heel', 'foot_index'), ('heel', 'big_toe'), ('heel', 'small_toe')))


@dataclass(frozen=True)
class Display:
    skeleton: bool = True
    center: bool = True
    trail: bool = True
    angles: bool = True
    panel: bool = True


def text(image, label, xy, scale=.55, color=WHITE):
    cv2.putText(image, label, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def fit(image, width, height):
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    a, b = max(1, round(w * scale)), max(1, round(h * scale))
    x, y = (width - a) // 2, (height - b) // 2
    out = np.full((height, width, 3), 20, np.uint8)
    out[y:y+b, x:x+a] = cv2.resize(image, (a, b), interpolation=cv2.INTER_AREA)
    return out


def encode(destination, fps, frames):
    import imageio_ffmpeg
    if not math.isfinite(fps) or not 0 < fps <= 1000:
        raise ValueError('Invalid FPS')
    first = next(frames, None)
    if first is None:
        raise ValueError('No frames')
    height, width = first.shape[:2]
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-nostdin', '-n', '-f', 'rawvideo',
           '-pix_fmt', 'bgr24', '-s', f'{width}x{height}', '-r', str(Fraction(fps).limit_denominator(100000)),
           '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-threads', '4', '-preset', 'veryfast',
           '-crf', '19', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(destination)]
    with tempfile.TemporaryFile() as errors, subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=errors) as proc:
        try:
            proc.stdin.write(first.tobytes())
            for image in frames:
                if image.shape != first.shape:
                    raise ValueError('Frame size changed')
                proc.stdin.write(image.tobytes())
            proc.stdin.close()
        except BrokenPipeError:
            pass
        except BaseException:
            proc.kill()
            raise
        if proc.wait():
            errors.seek(0)
            raise RuntimeError(errors.read(2048).decode(errors='replace'))


def fmt(value):
    return 'N/A' if value is None else f'{value:.3f}'


def draw_pose(image, trial, model, index, display):
    out = image.copy()
    pose, rows = trial.poses[model][index], trial.rows[model]
    r = rows[index]
    thickness = max(2, min(out.shape[:2]) // 240)
    if display.skeleton:
        for a, b in EDGES:
            pa, pb = pose.point(a), pose.point(b)
            if pa and pb:
                cv2.line(out, tuple(map(round, pa)), tuple(map(round, pb)), MINT, thickness, cv2.LINE_AA)
        for joint in MAP[model]:
            pt = pose.point(joint)
            if pt:
                cv2.circle(out, tuple(map(round, pt)), thickness * 2, WHITE, -1, cv2.LINE_AA)
    if display.trail:
        last = None
        start = index
        while start and r['timestamp_ms'] - rows[start-1]['timestamp_ms'] <= 1000.000001:
            start -= 1
        for row in rows[start:index + 1]:
            xy = (row['hip_mid_x_px'], row['hip_mid_y_px'])
            point = None if xy[0] is None else tuple(map(round, xy))
            if last and point:
                cv2.line(out, last, point, GOLD, thickness, cv2.LINE_AA)
            last = point
    if display.center and r['hip_mid_x_px'] is not None:
        cv2.circle(out, (round(r['hip_mid_x_px']), round(r['hip_mid_y_px'])), thickness * 4, GOLD, -1)
    return out


def pane(image, label, fid, seconds, rows=()):
    out = np.full((720, 426, 3), (32, 25, 21), np.uint8)
    out[48:560] = fit(image, 426, 512)
    text(out, label, (12, 30), .62, MINT)
    text(out, f'#{fid}   {seconds:.3f} s', (14, 584))
    for j, line in enumerate(rows):
        text(out, line, (14, 610 + j * 23), .52, GOLD if j == 0 else WHITE)
    return out


def model_pane(image, trial, name, index, display, condition):
    r = trial.rows[name][index]
    lines = []
    if display.panel:
        lines.extend([f"Hip Midpoint rise (px)  {fmt(r['hip_rise_px'])}",
                      f"Hip / ankle ratio  {fmt(r['hip_ankle_ratio'])}"])
    if display.angles:
        lines.extend(f"{j.title()} (deg)  {fmt(r[j + '_deg'])}" for j in ('trunk', 'hip', 'knee'))
    return pane(draw_pose(image, trial, name, index, display), f'{condition}  |  {name}',
                r['frame_id'], r['timestamp_ms'] / 1000, lines)


def replay(path, plan):
    if digest(path) != plan['video_sha256']:
        raise ValueError('入力動画が解析時と異なります。')
    for i, (fid, image) in enumerate(replay_frames(path, dict(plan['frames']))):
        if fid != plan['frames'][i][0] or image.shape[:2] != (plan['height'], plan['width']):
            raise ValueError('Frame alignment failed')
        yield image


def _playback(path, plan):
    # Apply the same index to pixels AND pose rows. Old/CFR plans are one-to-one.
    indices = plan.get('playback_indices', range(len(plan['frames'])))
    with closing(replay(path, plan)) as images:
        current = -1
        for index in indices:
            if not current <= index < len(plan['frames']) or index < 0:
                raise ValueError('Invalid playback index')
            while current < index:
                image = next(images)
                current += 1
            yield index, image


def render_2d(path, trial, display, condition, kind):
    for i, image in _playback(path, trial.plan):
        fid, t = trial.plan['frames'][i]
        if kind == 'original':
            yield fit(image, 1280, 720)
        elif kind == 'comparison':
            panes = [pane(image, f'{condition}  |  Original', fid, t)]
            panes.extend(model_pane(image, trial, n, i, display, condition) for n in (MP, RT))
            yield cv2.copyMakeBorder(np.hstack(panes), 0, 0, 1, 1, cv2.BORDER_CONSTANT)
        else:
            yield model_pane(image, trial, kind, i, display, condition)


def matched(plans):
    if set(plans) != set('NAP') or len({p['video_sha256'] for p in plans.values()}) != 3:
        raise ValueError('N/A/P は別撮影の3本を指定してください。')
    n = plans['N']
    for p in plans.values():
        if ((p['width'], p['height']) != (n['width'], n['height']) or
                p['interval'] != n['interval'] or abs(p['fps'] - n['fps']) > 1e-4 or
                len(p['frames']) != len(n['frames']) or
                any(abs(t - u) > .002 for (_, t), (_, u) in zip(p['frames'], n['frames']))):
            raise ValueError('N/A/P の FPS・区間・時刻を揃えてください（許容差 2 ms）。')


def nap_2d(paths, trials, display, model):
    matched({c: t.plan for c, t in trials.items()})
    with ExitStack() as stack:
        sources = [stack.enter_context(closing(replay(paths[c], trials[c].plan))) for c in 'NAP']
        for i, images in enumerate(zip(*sources, strict=True)):
            panes = [model_pane(im, trials[c], model, i, display, c) for c, im in zip('NAP', images)]
            yield cv2.copyMakeBorder(np.hstack(panes), 0, 0, 1, 1, cv2.BORDER_CONSTANT)
