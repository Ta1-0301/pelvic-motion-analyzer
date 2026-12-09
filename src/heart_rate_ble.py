"""Bluetooth SIG heart-rate notifications (requires Bleak >= 1.0 at runtime)."""

import asyncio
import logging
import queue
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone


HEART_RATE_SERVICE_UUID = "0000180d-0000-1000-8000-00805f9b34fb"
HEART_RATE_MEASUREMENT_UUID = "00002a37-0000-1000-8000-00805f9b34fb"
_SCAN_SECONDS = 5.0
_CONNECT_SECONDS = 20.0
_PAIR_SECONDS = 60.0
_GATT_SECONDS = 10.0
_CLEANUP_SECONDS = 5.0
_RECONNECT_DELAYS = (1.0, 2.0, 4.0)
_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class HeartRateSample:
    timestamp_utc: str
    monotonic_received_ns: int | None
    heart_rate_bpm: int | float
    device_id: str
    connection_status: str = "receiving"
    source_type: str = "ble"
    rr_intervals_s: tuple = ()
    energy_expended: int | None = None
    contact_detected: bool | None = None


@dataclass(frozen=True)
class HeartRateEvent:
    status: str
    timestamp_utc: str
    monotonic_received_ns: int
    detail: str = ""


def parse_heart_rate_measurement(
    data: bytes | bytearray,
) -> tuple[int, tuple[float, ...], int | None, bool | None]:
    """Decode a 2A37 value, raising ValueError for a malformed payload."""
    if not data:
        raise ValueError("Missing heart-rate flags")
    flags = data[0]
    if flags & 0xE0:
        raise ValueError("Reserved heart-rate flags are set")
    offset = 1

    def read_uint(size: int) -> int:
        nonlocal offset
        end = offset + size
        if end > len(data):
            raise ValueError("Truncated heart-rate field")
        value = int.from_bytes(data[offset:end], "little")
        offset = end
        return value

    bpm = read_uint(2 if flags & 0x01 else 1)
    contact = bool(flags & 0x02) if flags & 0x04 else None
    energy = read_uint(2) if flags & 0x08 else None
    remaining = len(data) - offset
    if flags & 0x10:
        if not remaining or remaining % 2:
            raise ValueError("Missing or incomplete RR interval")
        rr = tuple(read_uint(2) / 1024 for _ in range(remaining // 2))
    else:
        if remaining:
            raise ValueError("Unexpected bytes after heart-rate fields")
        rr = ()
    return bpm, rr, energy, contact


def _load_bleak():
    try:
        from bleak import BleakClient, BleakScanner
    except ImportError as exc:
        raise RuntimeError("BLE unavailable: install Bleak >= 1.0.") from exc
    return BleakScanner, BleakClient


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class BleHeartRateWorker:
    """Own a single BLE loop; nonblocking commands replace the current operation.

    Select an ID from the last scan. Use an unbounded queue for lossless delivery;
    a full bounded queue drops new items rather than blocking BLE. Stale-data
    detection belongs to the consumer, based on the last sample's timestamp.
    """

    def __init__(self, events: queue.Queue):
        self._events = events
        self._lock = threading.Lock()
        self._status = "idle"
        self._detail = ""
        self._devices: list[dict[str, str]] = []
        self._discovered = {}
        self._closed = False
        self._ready = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="BleHeartRateWorker", daemon=True
        )
        self._thread.start()
        self._ready.wait()

    def scan(self) -> None:
        self._submit("scan")

    def connect(self, device_id: str, *, pair: bool = False) -> None:
        self._submit("connect", device_id, pair)

    def disconnect(self) -> None:
        self._submit("disconnect")

    def close(self) -> None:
        """Stop BLE, release the loop, and join the thread. Safe to repeat."""
        with self._lock:
            if not self._closed:
                self._closed = True
                self._loop.call_soon_threadsafe(self._commands.put_nowait, ("close",))
        self._thread.join()

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "status": self._status,
                "devices": [device.copy() for device in self._devices],
                "detail": self._detail,
            }

    def _submit(self, *command) -> None:
        with self._lock:
            if not self._closed:
                self._loop.call_soon_threadsafe(self._commands.put_nowait, command)

    def _publish(self, item: HeartRateEvent | HeartRateSample) -> None:
        try:
            self._events.put_nowait(item)
        except queue.Full:
            pass

    def _set_status(
        self, status: str, detail: str = "", *, receipt: tuple[str, int] | None = None
    ) -> None:
        with self._lock:
            if (status, detail) == (self._status, self._detail):
                return
            self._status, self._detail = status, detail
        utc, monotonic_ns = receipt if receipt is not None else (_utc_now(), time.monotonic_ns())
        self._publish(HeartRateEvent(status, utc, monotonic_ns, detail))

    def _run(self) -> None:
        asyncio.run(self._manage())

    async def _manage(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._commands = asyncio.Queue()
        self._ready.set()
        operation = None
        while True:
            command, *args = await self._commands.get()
            if operation is not None:
                if command in ('disconnect', 'close') and not operation.done():
                    self._set_status('connecting', 'Disconnecting…')
                operation.cancel()
                await asyncio.gather(operation, return_exceptions=True)
                operation = None
            if command in ("disconnect", "close"):
                self._set_status("stopped")
                if command == "close":
                    return
            else:
                operation = asyncio.create_task(self._operate(command, args))

    async def _operate(self, command: str, args: list) -> None:
        try:
            if command == "scan":
                await self._scan()
            else:
                await self._connect(*args)
        except Exception as exc:
            self._set_status("error", f"BLE {command} failed: {str(exc) or type(exc).__name__}")

    async def _scan(self) -> None:
        self._discovered.clear()
        with self._lock:
            self._devices = []
        self._set_status("scanning")
        scanner, _ = _load_bleak()
        results = await asyncio.wait_for(
            scanner.discover(
                timeout=_SCAN_SECONDS, service_uuids=[HEART_RATE_SERVICE_UUID], return_adv=True
            ),
            timeout=_SCAN_SECONDS + _GATT_SECONDS,
        )
        names = {}
        for device, advertisement in results.values():
            self._discovered[device.address] = device
            names[device.address] = advertisement.local_name or device.name or device.address
        with self._lock:
            self._devices = [
                {"device_id": device_id, "name": name} for device_id, name in names.items()
            ]
        self._set_status("idle", "" if names else "No Heart Rate Service devices found.")

    async def _connect(self, device_id: str, pair: bool) -> None:
        if device_id not in self._discovered:
            raise ValueError("Scan and select a heart-rate device first.")
        self._set_status("connecting", "Pairing if needed." if pair else "")
        try:
            _, client_type = _load_bleak()
            await self._connection(client_type, device_id, pair)
        except Exception as exc:
            if pair:
                raise RuntimeError(f"Pair/connect: {str(exc) or type(exc).__name__}") from exc
            raise

        # Budget applies to the entire selection, even if a reconnect briefly works.
        reason = "Heart-rate device disconnected."
        for attempt, delay in enumerate(_RECONNECT_DELAYS, start=1):
            self._set_status("connecting", f"Reconnecting ({attempt}/{len(_RECONNECT_DELAYS)}).")
            await asyncio.sleep(delay)
            try:
                await self._connection(client_type, device_id, False)
                reason = "Heart-rate device disconnected."
            except Exception as exc:
                reason = str(exc) or type(exc).__name__
        raise RuntimeError(f"Reconnect attempts exhausted: {reason}")

    async def _connection(self, client_type, device_id: str, pair: bool) -> None:
        lost = asyncio.Event()
        accepting = False
        characteristic = None
        timeout = _PAIR_SECONDS if pair else _CONNECT_SECONDS
        client = client_type(
            self._discovered[device_id],
            disconnected_callback=lambda _: lost.set(),
            pair=pair,
            timeout=timeout,
            services=[HEART_RATE_SERVICE_UUID],
        )

        def notification(_sender, data):
            monotonic_ns = time.monotonic_ns()
            utc = _utc_now()
            if not accepting or lost.is_set():
                return
            try:
                bpm, rr, energy, contact = parse_heart_rate_measurement(data)
            except ValueError:
                return
            self._set_status("receiving", receipt=(utc, monotonic_ns))
            self._publish(HeartRateSample(
                utc, monotonic_ns, bpm, device_id,
                rr_intervals_s=rr, energy_expended=energy, contact_detected=contact,
            ))

        try:
            await asyncio.wait_for(client.connect(), timeout=timeout)
            if lost.is_set() or not client.is_connected:
                raise RuntimeError("Device disconnected during connection setup.")
            service = client.services.get_service(HEART_RATE_SERVICE_UUID)
            if service is None:
                raise RuntimeError("Device does not expose the Heart Rate Service (180D).")
            characteristic = service.get_characteristic(HEART_RATE_MEASUREMENT_UUID)
            if characteristic is None:
                raise RuntimeError("Device does not expose Heart Rate Measurement (2A37).")
            self._set_status("connected")
            accepting = True
            await asyncio.wait_for(client.start_notify(characteristic, notification), _GATT_SECONDS)
            if client.is_connected:
                await lost.wait()
        finally:
            accepting = False
            if lost.is_set():
                self._set_status('connecting', 'Heart-rate device disconnected.')
            # A new command may arrive while cleanup after a link loss is underway.
            # Finish cleanup before the next client is allowed to use the adapter.
            cleanup = asyncio.create_task(self._cleanup(client, characteristic))
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                await cleanup
                raise

    async def _cleanup(self, client, characteristic) -> None:
        try:
            if characteristic is not None and client.is_connected:
                await asyncio.wait_for(client.stop_notify(characteristic), _CLEANUP_SECONDS)
        except Exception:
            _LOG.warning("Could not stop heart-rate notifications", exc_info=True)
        finally:
            try:
                await asyncio.wait_for(client.disconnect(), _CLEANUP_SECONDS)
            except Exception:
                _LOG.warning("Could not disconnect heart-rate client", exc_info=True)
