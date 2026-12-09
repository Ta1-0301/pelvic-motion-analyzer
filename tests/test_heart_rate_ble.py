import asyncio
import queue
import threading
import time
from collections import deque
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src import heart_rate_ble as ble


SERVICE_UUID = '0000180d-0000-1000-8000-00805f9b34fb'
MEASUREMENT_UUID = '00002a37-0000-1000-8000-00805f9b34fb'
DEVICE_ID = '00:11:22:33:44:55'
WAIT_SECONDS = 3
RECONNECT_DELAYS = (0.01, 0.02, 0.03)


@pytest.mark.parametrize(
    ('payload', 'expected'),
    [
        (b'\x00\x48', (72, (), None, None)),
        (b'\x01\x2c\x01', (300, (), None, None)),
        (b'\x02\x48', (72, (), None, None)),  # Contact not supported.
        (b'\x04\x48', (72, (), None, False)),
        (b'\x06\x48', (72, (), None, True)),
        (b'\x08\x48\x34\x12', (72, (), 0x1234, None)),
        (b'\x10\x48\x00\x04\x00\x02', (72, (1.0, 0.5), None, None)),
        (b'\x1f\x2c\x01\x34\x12\x00\x03', (300, (0.75,), 0x1234, True)),
    ],
)
def test_parse_heart_rate_measurement(payload, expected):
    assert ble.parse_heart_rate_measurement(payload) == expected


@pytest.mark.parametrize(
    'payload',
    [
        b'', b'\x00', b'\x01\x2c', b'\x08\x48\x34', b'\x10\x48\x00\x04\x01',
        b'\x10\x48', b'\x00\x48\x01', b'\x20\x48',
    ],
)
def test_parse_rejects_malformed_packets(payload):
    with pytest.raises(ValueError):
        ble.parse_heart_rate_measurement(payload)


def eventually(predicate):
    deadline = time.monotonic() + WAIT_SECONDS
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    assert predicate(), 'Timed out waiting for the BLE worker'


def wait_for_event(events, status):
    deadline = time.monotonic() + WAIT_SECONDS
    seen = []
    while time.monotonic() < deadline:
        try:
            item = events.get(timeout=max(0, deadline - time.monotonic()))
        except queue.Empty:
            break
        if isinstance(item, ble.HeartRateEvent):
            seen.append(item.status)
            if item.status == status:
                return item
    pytest.fail(f'Expected BLE event {status!r}; saw {seen!r}')


class FakeBackend:
    def __init__(self):
        self.device = SimpleNamespace(address=DEVICE_ID, name=None)
        self.advertisement = SimpleNamespace(local_name='Test strap')
        self.characteristic = SimpleNamespace(uuid=MEASUREMENT_UUID)
        self.clients = []
        self.discovery_calls = []
        self.connect_errors = deque()
        self.calls = []
        self.attempts = queue.Queue()

    def record(self, operation):
        self.calls.append(
            (operation, threading.get_ident(), asyncio.get_running_loop())
        )

    def load(self):
        backend = self

        class Scanner:
            @staticmethod
            async def discover(*, timeout, service_uuids, return_adv):
                backend.record('discover')
                backend.discovery_calls.append((timeout, service_uuids, return_adv))
                return {DEVICE_ID: (backend.device, backend.advertisement)}

        class Client:
            def __init__(self, device, *, disconnected_callback, pair, timeout, services):
                backend.record('client')
                self.device = device
                self.disconnected_callback = disconnected_callback
                self.pair = pair
                self.timeout = timeout
                self.requested_services = services
                self.is_connected = False
                self.loop = asyncio.get_running_loop()
                self.notify_callback = None
                self.started = threading.Event()
                self.stopped = []
                self.disconnect_count = 0
                self.service = Mock()
                self.service.get_characteristic.return_value = backend.characteristic
                self.services = Mock()
                self.services.get_service.return_value = self.service
                backend.clients.append(self)

            async def connect(self):
                backend.record('connect')
                backend.attempts.put(self)
                if backend.connect_errors:
                    raise backend.connect_errors.popleft()
                self.is_connected = True

            async def start_notify(self, char, callback):
                backend.record('start_notify')
                assert self.is_connected
                assert char is backend.characteristic
                self.notify_callback = callback
                self.started.set()

            async def stop_notify(self, char):
                backend.record('stop_notify')
                self.stopped.append(char)
                self.notify_callback = None

            async def disconnect(self):
                backend.record('disconnect')
                self.disconnect_count += 1
                if self.is_connected:
                    self.is_connected = False
                    self.disconnected_callback(self)

            def notify(self, payload):
                assert self.started.wait(WAIT_SECONDS), 'Notification not registered'
                self.loop.call_soon_threadsafe(
                    self.notify_callback, backend.characteristic, bytearray(payload)
                )

            def lose_link(self):
                def drop():
                    self.is_connected = False
                    self.disconnected_callback(self)

                self.loop.call_soon_threadsafe(drop)

        return Scanner, Client


@pytest.fixture
def fake_bleak(monkeypatch):
    backend = FakeBackend()
    loader = Mock(side_effect=backend.load)
    monkeypatch.setattr(ble, '_load_bleak', loader)
    monkeypatch.setattr(ble, '_RECONNECT_DELAYS', RECONNECT_DELAYS)
    return backend, loader


@pytest.fixture
def worker_setup(fake_bleak):
    backend, loader = fake_bleak
    events = queue.Queue()
    worker = ble.BleHeartRateWorker(events)
    try:
        loader.assert_not_called()
        yield worker, backend, events
    finally:
        worker.close()


def scan(worker, events):
    worker.scan()
    wait_for_event(events, 'scanning')
    wait_for_event(events, 'idle')
    eventually(lambda: worker.snapshot()['status'] == 'idle')


def connect(worker, backend, events, *, pair=False):
    worker.connect(DEVICE_ID, pair=pair)
    wait_for_event(events, 'connecting')
    wait_for_event(events, 'connected')
    client = backend.attempts.get(timeout=WAIT_SECONDS)
    assert client.started.wait(WAIT_SECONDS), 'Notification not registered'
    return client


def assert_no_more_attempts(backend, delays=RECONNECT_DELAYS):
    with pytest.raises(queue.Empty):
        backend.attempts.get(timeout=sum(delays) + 0.1)


def test_scan_reports_devices_and_uses_background_loop(worker_setup):
    worker, backend, events = worker_setup
    snapshot = worker.snapshot()
    assert snapshot['status'] == 'idle'
    assert 'detail' in snapshot
    assert snapshot['devices'] == []

    scan(worker, events)

    assert len(backend.discovery_calls) == 1
    timeout, services, return_adv = backend.discovery_calls[0]
    assert timeout > 0
    assert services == [SERVICE_UUID]
    assert return_adv is True
    [device] = worker.snapshot()['devices']
    assert device['device_id'] == DEVICE_ID
    assert device['name'] == backend.advertisement.local_name
    [(_, thread_id, _)] = backend.calls
    assert thread_id != threading.get_ident()


def test_repeated_connect_disconnect_uses_same_loop_and_cleans_up(worker_setup):
    worker, backend, events = worker_setup
    scan(worker, events)

    for pair in (False, True):
        client = connect(worker, backend, events, pair=pair)
        assert client.device is backend.device
        assert client.pair is pair
        assert client.timeout > 0
        assert client.requested_services == [SERVICE_UUID]
        client.services.get_service.assert_called_with(SERVICE_UUID)
        client.service.get_characteristic.assert_called_with(MEASUREMENT_UUID)

        worker.disconnect()
        wait_for_event(events, 'stopped')
        eventually(lambda: worker.snapshot()['status'] == 'stopped')
        assert client.stopped == [backend.characteristic]
        assert client.disconnect_count == 1
        assert not client.is_connected
        assert_no_more_attempts(backend)

    assert len(backend.clients) == 2
    assert len({thread_id for _, thread_id, _ in backend.calls}) == 1
    assert all(thread_id != threading.get_ident() for _, thread_id, _ in backend.calls)
    assert len({loop for _, _, loop in backend.calls}) == 1


def test_close_cleans_up_active_connection_before_returning(fake_bleak):
    backend, _ = fake_bleak
    events = queue.Queue()
    worker = ble.BleHeartRateWorker(events)
    try:
        scan(worker, events)
        client = connect(worker, backend, events)
    finally:
        worker.close()

    assert client.stopped == [backend.characteristic]
    assert client.disconnect_count == 1
    assert not client.is_connected
    assert_no_more_attempts(backend)


def test_pairing_failure_reports_error_without_retrying(worker_setup):
    worker, backend, events = worker_setup
    scan(worker, events)
    backend.connect_errors.append(RuntimeError('Fake pairing denied'))

    worker.connect(DEVICE_ID, pair=True)

    event = wait_for_event(events, 'error')
    client = backend.attempts.get(timeout=WAIT_SECONDS)
    assert client.pair is True
    assert not client.started.is_set()
    assert event.detail
    eventually(lambda: worker.snapshot()['status'] == 'error')
    assert worker.snapshot()['detail']
    assert_no_more_attempts(backend)


def test_link_loss_retries_then_stops_at_retry_limit(worker_setup):
    worker, backend, events = worker_setup
    scan(worker, events)
    original = connect(worker, backend, events)
    backend.connect_errors.extend(
        RuntimeError('Fake reconnect failed') for _ in RECONNECT_DELAYS
    )

    original.lose_link()

    for _ in RECONNECT_DELAYS:
        backend.attempts.get(timeout=WAIT_SECONDS)
    wait_for_event(events, 'error')
    eventually(lambda: worker.snapshot()['status'] == 'error')
    assert_no_more_attempts(backend)


def test_disconnect_cancels_pending_reconnect(worker_setup, monkeypatch):
    worker, backend, events = worker_setup
    delays = (0.5,)
    monkeypatch.setattr(ble, '_RECONNECT_DELAYS', delays)
    scan(worker, events)
    client = connect(worker, backend, events)

    client.lose_link()
    wait_for_event(events, 'connecting')
    worker.disconnect()
    wait_for_event(events, 'stopped')

    assert worker.snapshot()['status'] == 'stopped'
    assert_no_more_attempts(backend, delays)


def test_notification_enqueues_decoded_sample_and_skips_malformed_packet(worker_setup):
    worker, backend, events = worker_setup
    scan(worker, events)
    client = connect(worker, backend, events)

    before_ns = time.monotonic_ns()
    client.notify(b'\x01\x48')  # A 16-bit measurement missing its high byte.
    client.notify(b'\x1e\x53\x34\x12\x00\x04\x00\x02')

    event = events.get(timeout=WAIT_SECONDS)
    assert isinstance(event, ble.HeartRateEvent)
    assert event.status == 'receiving'
    sample = events.get(timeout=WAIT_SECONDS)
    assert isinstance(sample, ble.HeartRateSample)
    assert event.monotonic_received_ns == sample.monotonic_received_ns
    assert event.timestamp_utc == sample.timestamp_utc

    assert sample.heart_rate_bpm == 83
    assert sample.device_id == DEVICE_ID
    assert sample.connection_status == 'receiving'
    assert sample.source_type == 'ble'
    assert sample.rr_intervals_s == (1.0, 0.5)
    assert sample.energy_expended == 0x1234
    assert sample.contact_detected is True
    assert datetime.fromisoformat(sample.timestamp_utc).utcoffset() == timedelta(0)
    assert before_ns <= sample.monotonic_received_ns <= time.monotonic_ns()
    assert worker.snapshot()['status'] == 'receiving'

    client.notify(b'\x00\x54')
    next_sample = events.get(timeout=WAIT_SECONDS)
    assert isinstance(next_sample, ble.HeartRateSample), 'Receiving event was repeated'
    assert next_sample.heart_rate_bpm == 84
