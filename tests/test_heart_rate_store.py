import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.data_export import create_session, list_analyses, save_analysis
from src.heart_rate_store import (
    list_recordings,
    list_syncs,
    load_recording,
    load_sync,
    save_recording,
    save_sync,
)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.reader(stream))


class HeartRateStoreTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "measurements"
        self.session_id = self.session()
        self.parent = self.root / self.session_id / "heart-rate"
        self.stamp = {"participant_id": "P01", "session_id": self.session_id}

    def session(self):
        return create_session(self.root, "P01", "2026-12-02", {})["session_id"]

    def recording(self, **overrides):
        args = {"metadata": {}, "samples": [], "gaps": []} | overrides
        return save_recording(self.root, self.session_id, **args)

    def sync(self, recording, **overrides):
        args = {"metadata": {}, "frames": [], "summary": []} | overrides
        return save_sync(self.root, self.session_id, recording.name, **args)

    def test_recording_round_trip_and_raw_column_order(self):
        utc = datetime(2026, 12, 2, 9, 0, tzinfo=timezone.utc)
        sample = {"note": "=unsafe", "heart_rate_bpm": 152, "participant_id": "untrusted",
                  "session_id": "untrusted", "timestamp_utc": utc, "elapsed_seconds": 0.5,
                  "monotonic_received_ns": 9007199254740993, "device_id": None,
                  "connection_status": "connected", "source_type": "ble", "contact": False}
        extra = {"video_id": "V1", "baseline_id": "B1", "speed": 8.5, "started_utc": utc}
        path = self.recording(metadata=extra | {"participant_id": "untrusted"},
                              samples=iter([sample, {"heart_rate_bpm": float("nan")}]),
                              gaps=[{"start": 1, "end": None, "session_id": "untrusted"}])
        self.assertEqual(path.parent, self.parent)
        self.assertEqual(read_csv(path / "heart_rate_raw.csv"), [
            ["participant_id", "session_id", "timestamp_utc", "elapsed_seconds", "heart_rate_bpm",
             "device_id", "monotonic_received_ns", "connection_status", "source_type", "note", "contact"],
            ["P01", self.session_id, utc.isoformat(), "0.5", "152", "", "9007199254740993",
             "connected", "ble", "'=unsafe", "False"],
            ["P01", self.session_id, "", "", "", "", "", "", "ble", "", ""],
        ])
        loaded = load_recording(self.root, self.session_id, path.name)
        self.assertEqual(loaded["metadata"], extra | self.stamp | {
            "recording_id": path.name, "source_type": "ble", "started_utc": utc.isoformat(),
        })
        self.assertEqual(loaded["samples"][0], sample | self.stamp | {"timestamp_utc": utc.isoformat()})
        self.assertIsNone(loaded["samples"][1]["heart_rate_bpm"])
        self.assertEqual(loaded["gaps"], [{"start": 1, "end": None} | self.stamp])
        self.assertEqual(loaded, json.loads((path / "heart_rate_recording.json").read_bytes()))
        self.assertEqual(sample["participant_id"], "untrusted")

    def test_sync_round_trip_order_and_immutable_exports(self):
        legacy = save_analysis(self.root, self.session_id, summary={}, frames=[], landmarks=[], metadata={})
        recording = self.recording(metadata={"source_type": "ble"})
        existing = [self.root / self.session_id / "session_metadata.json", *legacy.iterdir(), *recording.iterdir()]
        before = {path: path.read_bytes() for path in existing}
        extra = {"video_id": "V1", "baseline_id": "B1", "speed": 10,
                 "offset_seconds": -0.75, "plot": {"axis": "timestamp_s"}}
        graph = "<html><script>Plotly.newPlot('chart', []);</script></html>"
        path = self.sync(recording, metadata=extra | {"recording_id": "untrusted", "sync_id": "untrusted"},
                         frames=iter([{"frame_id": 0, "timestamp_s": 1.0, "heart_rate_bpm": float("inf")}]),
                         summary={"count": 1, "valid": False, "participant_id": "untrusted"},
                         graph_html=graph)
        later = self.sync(recording, summary=[{"count": 0}])
        self.assertEqual(list_syncs(self.root, self.session_id, recording.name), [later, path])
        self.assertIn(recording, path.parents)
        self.assertEqual((path / "graph.html").read_text(encoding="utf-8"), graph)
        self.assertFalse((later / "graph.html").exists())
        ids = self.stamp | {"recording_id": recording.name, "sync_id": path.name}
        stamp = ids | {"source_type": "ble"}
        self.assertEqual(load_sync(self.root, self.session_id, recording.name, path.name), {
            "metadata": extra | stamp | {"artifacts": ["graph.html"]},
            "frames": [{"frame_id": 0, "timestamp_s": 1.0, "heart_rate_bpm": None} | stamp],
            "summary": {"count": 1, "valid": False} | stamp,
        })
        self.assertEqual(read_csv(path / "synchronized_metrics.csv"), [
            [*ids, "frame_id", "timestamp_s", "heart_rate_bpm", "source_type"],
            [*ids.values(), "0", "1.0", "", "ble"],
        ])
        self.assertEqual(read_csv(path / "session_summary.csv"), [
            [*ids, "count", "valid", "source_type"], [*ids.values(), "1", "False", "ble"],
        ])
        self.assertEqual(before, {path: path.read_bytes() for path in existing})
        self.assertEqual(list_analyses(self.root, self.session_id), [legacy])
        self.assertEqual(list_recordings(self.root, self.session_id), [recording])

    def test_mock_requires_explicit_preview_and_empty_hr_summary(self):
        recording = self.recording(samples=[{"source_type": "mock", "heart_rate_bpm": 141}])
        with self.assertRaises(ValueError):
            self.recording(metadata={"source_type": "mock"}, samples=[{"source_type": "ble"}])
        with self.assertRaises(ValueError):
            self.sync(recording, metadata={"source_type": "ble", "mock_preview": True})
        with self.assertRaises(ValueError):
            self.sync(recording, summary={"mean_hr_bpm": None})
        with self.assertRaises(ValueError):
            self.sync(recording, summary={"mock_preview": True, "min_heart_rate": 141})
        with self.assertRaises(ValueError):
            self.sync(self.recording(), metadata={"source_type": "mock", "mock_preview": True})
        self.assertEqual(list_syncs(self.root, self.session_id, recording.name), [])
        path = self.sync(recording, frames=[{"heart_rate_bpm": 141}], summary={
            "mock_preview": True, "mean_hr_bpm": float("nan"), "heart_rate_count": "", "cadence": 167,
        })
        loaded = load_sync(self.root, self.session_id, recording.name, path.name)
        self.assertEqual(loaded["metadata"]["source_type"], "mock")
        self.assertIs(loaded["metadata"]["mock_preview"], True)
        self.assertEqual(loaded["frames"][0]["heart_rate_bpm"], 141)
        row = loaded["summary"]
        self.assertEqual((row["mean_hr_bpm"], row["heart_rate_count"], row["cadence"]), (None, None, 167))
        cols, cells = read_csv(path / "session_summary.csv")
        self.assertEqual([cells[cols.index(key)] for key in ("mean_hr_bpm", "heart_rate_count")], ["", ""])

    def test_id_validation_linkage_and_incomplete_records(self):
        first, second = self.recording(), self.recording()
        sync = self.sync(first)
        self.assertEqual(list_recordings(self.root, self.session_id), [second, first])
        self.assertEqual(list_recordings(self.root, "missing"), [])
        self.assertEqual(list_syncs(self.root, self.session(), first.name), [])
        with self.assertRaises(FileNotFoundError):
            save_sync(self.root, self.session(), first.name, metadata={}, frames=[], summary=[])
        with self.assertRaises(FileNotFoundError):
            load_sync(self.root, self.session_id, second.name, sync.name)
        with self.assertRaises(FileNotFoundError):
            load_recording(self.root, self.session_id, first.name.upper())
        for invalid in ("../outside", r"..\outside", "C:drive", "x.", "NUL", "COM1", "", "Ｐ01", None):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                list_recordings(self.root, invalid)
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                list_syncs(self.root, self.session_id, invalid)
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                load_sync(self.root, self.session_id, first.name, invalid)
        (second / "heart_rate_raw.csv").unlink()
        (sync / "session_summary.csv").unlink()
        self.assertEqual(list_recordings(self.root, self.session_id), [first])
        self.assertEqual(list_syncs(self.root, self.session_id, first.name), [])

    def test_atomic_publish_and_owned_lock_cleanup(self):
        recording = self.recording()
        lock = self.parent / ".writer.lock"
        lock.write_bytes(b"another writer")
        with self.assertRaises(FileExistsError):
            self.recording()
        with self.assertRaises(FileExistsError):
            self.sync(recording)
        self.assertEqual(lock.read_bytes(), b"another writer")
        lock.unlink()
        rename = Path.rename

        def check_staging_then_fail(pending, target):
            self.assertTrue(lock.is_file())
            self.assertEqual(list_recordings(self.root, self.session_id), [recording])
            self.assertEqual(list_syncs(self.root, self.session_id, recording.name), [])
            self.assertTrue(pending.name.startswith(".pending-"))
            self.assertTrue(any(pending.iterdir()))
            raise OSError("publish failed")

        with patch.object(Path, "rename", check_staging_then_fail):
            with self.assertRaisesRegex(OSError, "publish failed"):
                self.recording()
            with self.assertRaisesRegex(OSError, "publish failed"):
                self.sync(recording)
        self.assertEqual(list(self.parent.iterdir()), [recording])
        self.assertEqual(list((recording / "syncs").iterdir()), [])

        def replace_lock_then_publish(pending, target):
            lock.unlink()
            lock.write_bytes(b"replacement owner")
            return rename(pending, target)

        with patch.object(Path, "rename", replace_lock_then_publish):
            self.sync(recording)
        self.assertEqual(lock.read_bytes(), b"replacement owner")

    def test_existing_destination_is_never_replaced(self):
        first = self.recording()
        before = {p.name: p.read_bytes() for p in first.iterdir()}
        with patch("src.heart_rate_store._record_id", return_value=first.name):
            with self.assertRaises(FileExistsError):
                self.recording(metadata={"different": True})
        self.assertEqual({p.name: p.read_bytes() for p in first.iterdir()}, before)
        self.assertEqual(list(self.parent.iterdir()), [first])

    def test_symlinks_are_not_followed(self):
        outside = self.root / "outside"
        outside.mkdir()
        try:
            self.parent.symlink_to(outside, target_is_directory=True)
        except (NotImplementedError, OSError) as error:
            self.skipTest(f"Symlink unavailable: {error}")
        with self.assertRaises(FileNotFoundError):
            self.recording()
        self.assertEqual(list_recordings(self.root, self.session_id), [])
        self.assertEqual(list(outside.iterdir()), [])
        self.parent.unlink()
        recording = self.recording()
        lock = self.parent / ".writer.lock"
        lock.symlink_to(outside / "absent")
        with self.assertRaises(FileExistsError):
            self.recording()
        self.assertTrue(lock.is_symlink())
        self.assertFalse((outside / "absent").exists())
        artifact = recording / "heart_rate_raw.csv"
        artifact.rename(outside / artifact.name)
        artifact.symlink_to(outside / artifact.name)
        self.assertEqual(list_recordings(self.root, self.session_id), [])
        with self.assertRaises(FileNotFoundError):
            load_recording(self.root, self.session_id, recording.name)

    def test_remote_plotly_assets_are_rejected_without_publication(self):
        recording = self.recording()
        with self.assertRaises(ValueError):
            self.sync(recording, graph_html='<script src="https://cdn.plot.ly/plotly.js"></script>')
        self.assertEqual(list_syncs(self.root, self.session_id, recording.name), [])


if __name__ == "__main__":
    unittest.main()
