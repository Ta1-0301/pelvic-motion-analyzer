"""Process-owned recorder: BLE notifications are drained even when no UI is open."""
from __future__ import annotations

import atexit
from collections import deque
from dataclasses import asdict
from datetime import datetime, timezone
import math
from queue import Empty, Queue
from threading import Event, Lock, RLock, Thread
import time

from .heart_rate_ble import BleHeartRateWorker, HeartRateEvent, HeartRateSample

STALE_SECONDS = 5
MAX_DURATION_SECONDS = 4 * 3600
MAX_SAMPLES = 100_000


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec='microseconds')


class MockHeartRateSource:
    """Deterministic UI exercise; never a source of research observations."""

    @staticmethod
    def sample(index, timestamp, received_ns):
        bpm = round(112 + 11 * math.sin(index / 10) + 4 * math.sin(index / 3))
        return HeartRateSample(timestamp, received_ns, bpm, 'mock-demo', source_type='mock')


class HeartRateSessionService:
    def __init__(self, worker_factory=BleHeartRateWorker):
        self._queue = Queue()
        self.worker = worker_factory(self._queue)
        self._lock = RLock()
        self._closed = Event()
        self._mode = 'ble'
        self._mock_on = False
        self._mock_next_ns = 0
        self._mock_index = 0
        self._live = deque(maxlen=MAX_SAMPLES)
        self._connected_ns = None
        self._requested_device = None
        self._connect_requested_ns = 0
        self._ble_suspended = False
        self._record = None
        self._pending = None
        self._saving = False
        self._thread = Thread(target=self._loop, name='heart-rate-session', daemon=True)
        self._thread.start()

    def _busy(self):
        if self._record is not None:
            raise ValueError('記録を停止してから操作してください。')

    def _require_owner(self, session_id):
        if self._record and self._record['metadata']['session_id'] != session_id:
            raise ValueError('記録中のセッションに戻ってから操作してください。')

    def select_source(self, source):
        if source not in {'ble', 'mock'}:
            raise ValueError('不明な心拍ソースです。')
        with self._lock:
            self._busy()
            if source != self._mode:
                if self._mode == 'ble':
                    self.worker.disconnect()
                self._mode, self._mock_on = source, False
                self._live.clear()

    def scan(self):
        with self._lock:
            self._busy()
            self.worker.scan()

    def connect(self, device, *, pair=False):
        with self._lock:
            self._busy()
            if self._mode != 'ble':
                raise ValueError('BLEソースに切り替えてください。')
            self._drain()
            requested_at = time.monotonic_ns()
            self.worker.connect(device, pair=pair)
            self._requested_device, self._connect_requested_ns = device, requested_at
            self._connected_ns = None
            self._ble_suspended = False
            self._live.clear()

    def start_mock(self, session_id):
        with self._lock:
            self._require_owner(session_id)
            if self._mode != 'mock':
                raise ValueError('モックソースに切り替えてください。')
            if not self._mock_on:
                self._mock_on = True
                self._mock_next_ns = time.monotonic_ns()
                self._mock_index = 0
                self._live.clear()

    def disconnect(self, session_id):
        with self._lock:
            self._require_owner(session_id)
            self._drain()
            if self._mode == 'ble':
                self._ble_suspended = True
                self.worker.disconnect()
            else:
                self._mock_on = False
            self._open_gap(time.monotonic_ns(), 'manual_disconnect')

    def start(self, session, *, treadmill_speed_kmh=None, expected_interval_seconds=None):
        with self._lock:
            self._busy()
            if self._pending is not None:
                raise ValueError('停止済みの記録を先に保存または破棄してください。')
            if not self.view(seconds=1)['current']:
                raise ValueError('心拍の受信を確認してから記録してください。')
            now = time.monotonic_ns()
            self._record = dict(metadata=dict(session_id=session['session_id'], participant_id=session['participant_id'],
                                               source_type=self._mode, device_id=self._live[-1].device_id,
                                               treadmill_speed_kmh=treadmill_speed_kmh,
                                               heart_rate_recording_start_time=utc_now(), start_monotonic_ns=now,
                                               expected_interval_seconds=expected_interval_seconds if self._mode == 'ble' else None,
                                               timestamp_basis='PC reception; elapsed calculated with monotonic clock'),
                                samples=[], gaps=[], gap=None, last_ns=None)

    def stop(self, session_id):
        with self._lock:
            self._require_owner(session_id)
            self._drain()
            if self._record is not None:
                self._finish(time.monotonic_ns(), 'user_stop')

    def _finish(self, now, reason):
        rec = self._record
        self._mark_stale(now)
        self._close_gap(now)
        rec['metadata'].update(duration_seconds=self._elapsed(now), ended_at_utc=utc_now(), stop_reason=reason,
                               stale_threshold_seconds=STALE_SECONDS)
        self._pending = dict(metadata=rec['metadata'], samples=rec['samples'], gaps=rec['gaps'])
        self._record = None

    def save(self, root, session_id, save_recording):
        with self._lock:
            pending = self._pending
            if pending is None or pending['metadata']['session_id'] != session_id or self._saving:
                raise ValueError('このセッションに保存できる停止済みの記録がありません。')
            self._saving = True
        try:
            path = save_recording(root, session_id, **pending)
        except BaseException:
            with self._lock:
                self._saving = False
            raise
        with self._lock:
            self._pending = None
            self._saving = False
        return path

    def discard(self, session_id):
        with self._lock:
            if self._pending and self._pending['metadata']['session_id'] == session_id and not self._saving:
                self._pending = None

    def _elapsed(self, ns):
        return max(0., (ns - self._record['metadata']['start_monotonic_ns']) / 1e9)

    def _open_gap(self, now, reason):
        rec = self._record
        if rec and rec['gap'] is None:
            rec['gap'] = dict(start_elapsed_seconds=self._elapsed(now), reason=reason)

    def _close_gap(self, now):
        rec = self._record
        if rec and rec['gap']:
            gap = rec['gap'] | dict(end_elapsed_seconds=self._elapsed(now))
            if gap['end_elapsed_seconds'] > gap['start_elapsed_seconds']:
                rec['gaps'].append(gap)
            rec['gap'] = None

    def _mark_stale(self, now):
        rec = self._record
        if rec:
            last = rec['last_ns'] or rec['metadata']['start_monotonic_ns']
            if now - last >= STALE_SECONDS * 1e9:
                # Start at the last real observation, not five seconds later.
                self._open_gap(last + 1000, 'notification_timeout')

    def _consume(self, item):
        if isinstance(item, HeartRateEvent):
            if self._mode == 'ble' and item.monotonic_received_ns >= self._connect_requested_ns:
                if item.status == 'connected':
                    self._connected_ns = item.monotonic_received_ns
                if item.status in {'idle', 'stopped', 'error', 'scanning', 'connecting'}:
                    self._connected_ns = None
                    self._mark_stale(item.monotonic_received_ns)
                    self._open_gap(item.monotonic_received_ns, item.status)
            return
        if not isinstance(item, HeartRateSample) or item.source_type != self._mode:
            return
        rec = self._record
        ns = item.monotonic_received_ns
        if ns is None or (rec and item.device_id != rec['metadata']['device_id']):
            return
        if self._mode == 'ble' and (self._ble_suspended or (self._requested_device is not None and (
                item.device_id != self._requested_device or self._connected_ns is None or ns < self._connected_ns))):
            return
        self._live.append(item)
        if not rec or ns < rec['metadata']['start_monotonic_ns']:
            return
        self._mark_stale(ns)
        self._close_gap(ns)
        rec['samples'].append(asdict(item) | dict(elapsed_seconds=self._elapsed(ns)))
        rec['last_ns'] = ns
        if len(rec['samples']) >= MAX_SAMPLES:
            self._finish(ns, 'sample_limit')

    def _drain(self):
        for _ in range(2048):
            try:
                item = self._queue.get_nowait()
            except Empty:
                break
            self._consume(item)

    def _loop(self):
        while not self._closed.wait(.10):
            with self._lock:
                self._drain()
                now = time.monotonic_ns()
                if self._mock_on and now >= self._mock_next_ns:
                    self._consume(MockHeartRateSource.sample(self._mock_index, utc_now(), now))
                    self._mock_index += 1
                    self._mock_next_ns = now + 10**9
                self._mark_stale(now)
                if self._record and self._elapsed(now) >= MAX_DURATION_SECONDS:
                    self._finish(now, 'duration_limit')

    def _fresh(self, now):
        return bool(self._live and now - self._live[-1].monotonic_received_ns < STALE_SECONDS * 1e9)

    def view(self, seconds=60):
        with self._lock:
            self._drain()
            state = self.worker.snapshot() if self._mode == 'ble' else dict(
                status='receiving' if self._mock_on else 'idle', devices=[], detail='')
            now = time.monotonic_ns()
            fresh = self._fresh(now)
            if fresh and self._mode == 'ble':
                fresh = not self._ble_suspended and (self._requested_device is None or (
                    self._connected_ns is not None and self._live[-1].monotonic_received_ns >= self._connected_ns))
            if state['status'] in {'connected', 'receiving', 'stopped'} and not fresh:
                # No stale numeric value, and do not label a brand new subscription as stalled immediately.
                if (state['status'] != 'connected' or (self._connected_ns is not None
                        and now - self._connected_ns >= STALE_SECONDS * 1e9)):
                    state['status'] = 'stopped'
            record, pending = self._record, self._pending
            origin = record['metadata']['start_monotonic_ns'] if record else (
                self._live[0].monotonic_received_ns if self._live else now)
            if record:
                points = record['samples']
                if seconds:
                    # Slice the tail before filtering (a notifying peripheral can send faster than 1 Hz).
                    cutoff = (now - origin) / 1e9 - seconds
                    lo, hi = 0, len(points)
                    while lo < hi:
                        mid = (lo + hi) // 2
                        if points[mid]['elapsed_seconds'] < cutoff:
                            lo = mid + 1
                        else:
                            hi = mid
                    points = points[lo:]
                rows = [(row['elapsed_seconds'], row['heart_rate_bpm']) for row in points]
            else:
                cutoff_ns = now - seconds * 1e9 if seconds else origin
                rows = []
                for p in reversed(self._live):
                    if p.monotonic_received_ns < cutoff_ns:
                        break
                    rows.append(((p.monotonic_received_ns - origin) / 1e9, p.heart_rate_bpm))
                rows.reverse()
            gaps = list(record['gaps']) if record else []
            if record and record['gap'] is not None:
                gaps.append(record['gap'] | dict(end_elapsed_seconds=self._elapsed(now)))
            return dict(state, source=self._mode, mock_on=self._mock_on, points=rows, gaps=gaps,
                        current=self._live[-1].heart_rate_bpm if fresh and state['status'] == 'receiving' else None,
                        last_received_utc=self._live[-1].timestamp_utc if self._live else None,
                        recording=record['metadata']['session_id'] if record else None,
                        pending=pending['metadata']['session_id'] if pending else None,
                        pending_samples=len(pending['samples']) if pending else 0,
                        pending_reason=pending['metadata']['stop_reason'] if pending else None,
                        last_recorded_count=len(record['samples']) if record else 0)

    def close(self):
        self._closed.set()
        try:
            self.worker.close()
        finally:
            self._thread.join(timeout=4)


_instance_lock = Lock()
_instance = None


def get_service():
    # A Streamlit rerun (or second local browser tab) never constructs another worker.
    global _instance
    with _instance_lock:
        if _instance is None:
            _instance = HeartRateSessionService()
            atexit.register(_instance.close)
        return _instance
