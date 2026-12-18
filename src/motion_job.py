"""An isolated subprocess owns all torch state. No pickle or executable input from clients."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import subprocess
import threading
import time

import numpy as np

from .model_analysis import clip_plan
from .model_video import matched

WORKER = Path(__file__).with_name('motion_worker.py')
DEFAULT_PYTHON = WORKER.parents[1] / '.venv-3d' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
JOINTS = 'root right_hip right_knee right_foot left_hip left_knee left_foot spine thorax neck_base head left_shoulder left_elbow left_wrist right_shoulder right_elbow right_wrist'.split()


def validate(result, plans):
    if result['joints'] != JOINTS or set(result['trials']) != set(plans):
        raise ValueError('MotionBERT schema mismatch')
    for c, rows in result['trials'].items():
        for row, (fid, t) in zip(rows, plans[c]['frames'], strict=True):
            if row['frame_id'] != fid or row['timestamp_ms'] != t*1000:
                raise ValueError('MotionBERT frame mismatch')
            if row['xyz'] is not None:
                xyz = np.asarray(row['xyz'], dtype=float)
                if xyz.shape != (17,3) or not np.isfinite(xyz).all():
                    raise ValueError('MotionBERT joint mismatch')
    return result


class MotionJob:
    def __init__(self, tag, uploads, interval, device, mirrored, speed, origin='unknown'):
        self.tag, self.status, self.error, self.result = tag, '3D 環境を確認中', None, None
        self.cancel = threading.Event()
        self.thread = threading.Thread(target=self._run, args=(uploads, interval, device, mirrored, speed, origin), daemon=True)
        self.thread.start()

    def _run(self, uploads, interval, device, mirrored, speed, origin):
        try:
            exe = Path(os.getenv('PELVI_3D_PYTHON', DEFAULT_PYTHON))
            if not exe.is_file():
                raise RuntimeError('3D 専用 Python がありません。README の .venv-3d を構築してください。')
            with TemporaryDirectory(prefix='motion_') as tmp:
                folder = Path(tmp)
                plans = {}
                for c, upload in uploads.items():
                    if c not in ('N','A','P'):
                        raise ValueError('Invalid condition')
                    path = folder/(c+'.mp4')
                    with upload.getbuffer() as buf, path.open('xb') as file:
                        file.write(buf)
                    plans[c] = clip_plan(path, interval, require_constant_rate=True)
                    if len(plans[c]['frames']) > 600:
                        raise ValueError('3D は各条件 600 フレームまで。区間を短くしてください。')
                if len(plans) > 1:
                    matched(plans)
                request = dict(plans=plans, device=device, mirrored=mirrored, speed_kmh=speed, origin=origin)
                (folder/'request.json').write_text(json.dumps(request), encoding='utf-8')
                if self.cancel.is_set():
                    raise RuntimeError('キャンセルしました。')
                self.status = 'MMPose 起動・モデル読込中（初回はダウンロード）'
                log = folder/'worker.log'
                start = time.monotonic()
                with log.open('wb') as out, subprocess.Popen([str(exe), '-I', '-u', str(WORKER), tmp],
                        stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL) as proc:
                    while proc.poll() is None:
                        if self.cancel.wait(.5) or time.monotonic()-start > 1800:
                            # On Windows the venv launcher may have spawned the actual interpreter.
                            if os.name == 'nt' and proc.poll() is None:
                                subprocess.run(['taskkill', '/T', '/F', '/PID', str(proc.pid)], capture_output=True)
                            if proc.poll() is None:
                                proc.kill()
                            proc.wait()
                            raise RuntimeError('キャンセルまたは30分タイムアウト。')
                        lines = log.read_text(errors='replace').splitlines()
                        if lines and lines[-1].startswith(('N ', 'A ', 'P ', 'Load ', 'Complete')):
                            self.status = lines[-1][:120]
                if proc.returncode:
                    lines = log.read_text(errors='replace').splitlines()
                    msg = next((s for s in reversed(lines) if 'Error' in s), lines[-1] if lines else str(proc.returncode))
                    if 'memory' in msg.lower():
                        raise RuntimeError('メモリ不足。CPU・短い区間に変更してください。')
                    raise RuntimeError(msg[-500:])
                data = json.loads((folder/'result.json').read_text(encoding='utf-8'))
                self.result = validate(data, plans) | request
        except Exception as exc:
            self.error = f'{type(exc).__name__}: {exc}'
