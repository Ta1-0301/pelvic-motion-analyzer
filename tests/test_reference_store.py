import csv
from datetime import datetime, timedelta
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.data_export import create_session, list_analyses, list_sessions, load_analysis, save_analysis
from src.reference_store import (
    list_baselines,
    list_comparisons,
    load_baseline,
    load_baseline_representative,
    load_comparison,
    load_comparison_summary,
    save_baseline,
    save_comparison,
)


JPEG = b"\xff\xd8\xff\xe0"
PNG = b"\x89PNG\r\n\x1a\n"
WEBP = b"RIFF\x04\x00\x00\x00WEBP"
STAMP_COLUMNS = ["participant_id", "session_id", "baseline_id", "comparison_id", "measurement_timestamp"]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.reader(stream))


class ReferenceStoreTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "measurements"

    def session(self, participant_id="P01"):
        return create_session(self.root, participant_id, "2026-12-02", {})["session_id"]

    def baseline(self, participant_id="P01", **overrides):
        args = {"metadata": {"samples": [{}]}, "images": [(".png", PNG)], "landmarks": []}
        return save_baseline(self.root, participant_id, **(args | overrides))

    def comparison(self, session_id, baseline_id, **overrides):
        args = {"metadata": {}, "summary": [], "frames": [], "landmarks": []}
        return save_comparison(self.root, session_id, baseline_id, **(args | overrides))

    def test_baselines_round_trip_in_sample_and_newest_order(self):
        self.assertEqual(list_baselines(self.root, "P01"), [])
        images = [("JPEG", JPEG), (".png", PNG), (".webp", WEBP), (".jpg", JPEG + b"last")]
        metadata = {"participant_id": "ignored", "baseline_id": "ignored",
                    "aggregate": {"angle": 2.5}, "samples": [{"index": i} for i in range(len(images))]}
        baseline = self.baseline(metadata=metadata, images=images,
                                 landmarks=[{"sample_index": 2, "x": 0.5}])
        later = self.baseline()
        (baseline.parent / "baseline-unpublished").mkdir()
        self.assertEqual(baseline.parent.parent, self.root / "baselines")
        self.assertTrue(baseline.name.startswith("baseline-"))
        self.assertEqual(sorted(p.name for p in baseline.iterdir()), [
            "baseline_metadata.json", "landmarks.csv", "sample-0.jpeg", "sample-1.png",
            "sample-2.webp", "sample-3.jpg",
        ])
        loaded = load_baseline(self.root, "P01", baseline.name)
        self.assertEqual(loaded["images"], [data for _, data in images])
        self.assertEqual(loaded["metadata"]["aggregate"], {"angle": 2.5})
        self.assertEqual(loaded["metadata"]["samples"], metadata["samples"])
        self.assertEqual(loaded["metadata"]["participant_id"], "P01")
        baselines = list_baselines(self.root, "P01")
        self.assertEqual([entry["baseline_id"] for entry in baselines], [later.name, baseline.name])
        self.assertEqual(baselines[1], loaded["metadata"])
        self.assertEqual(read_csv(baseline / "landmarks.csv"), [["sample_index", "x"], ["2", "0.5"]])

    def test_comparison_schema_stamps_and_typed_round_trip(self):
        session = self.session()
        baseline = self.baseline()
        supplied = {key: "ignored" for key in STAMP_COLUMNS}
        run = self.comparison(session, baseline.name, metadata=supplied | {"kind": "image"},
                              summary=[{"angle": -2.5, "note": "=unsafe"} | supplied],
                              frames=[{"frame": 0, "valid": False}, {"frame": 1, "value": float("nan")}],
                              landmarks=[{"frame": 0, "x": 0.5}], image=(".jpg", JPEG))
        later = self.comparison(session, baseline.name)
        (run.parent / "comparison-unpublished").mkdir()
        self.assertEqual(run.parent.parent, self.root / session)
        self.assertEqual(list_comparisons(self.root, session, baseline.name), [later, run])
        self.assertEqual({p.name for p in run.iterdir()}, {
            "comparison_summary.csv", "comparison_frames.csv", "landmarks.csv", "comparison_metadata.json",
            "image.jpg", "comparison_catalog.json",
        })
        self.assertEqual({p.name for p in later.iterdir()}, {
            "comparison_summary.csv", "comparison_frames.csv", "landmarks.csv", "comparison_metadata.json",
            "comparison_catalog.json",
        })
        loaded = load_comparison(run)
        stamp = {key: loaded["metadata"][key] for key in STAMP_COLUMNS}
        timestamp = stamp["measurement_timestamp"]
        self.assertEqual(datetime.fromisoformat(timestamp).utcoffset(), timedelta(0))
        self.assertEqual(list(stamp.values()), ["P01", session, baseline.name, run.name, timestamp])
        self.assertEqual(loaded, {
            "metadata": {"kind": "image"} | stamp,
            "summary": [{"angle": -2.5, "note": "=unsafe"} | stamp],
            "frames": [{"frame": 0, "valid": False} | stamp, {"frame": 1, "value": None} | stamp],
            "image": JPEG,
        })
        self.assertEqual(read_csv(run / "comparison_summary.csv"), [
            STAMP_COLUMNS + ["angle", "note"], list(stamp.values()) + ["-2.5", "'=unsafe"],
        ])
        self.assertEqual(read_csv(run / "comparison_frames.csv"), [
            STAMP_COLUMNS + ["frame", "valid", "value"],
            list(stamp.values()) + ["0", "False", ""], list(stamp.values()) + ["1", "", ""],
        ])
        self.assertEqual(read_csv(run / "landmarks.csv"), [["frame", "x"], ["0", "0.5"]])
        self.assertIsNone(load_comparison(later)["image"])
        self.assertEqual(read_csv(later / "comparison_frames.csv"), [STAMP_COLUMNS])
        self.assertEqual(supplied, dict.fromkeys(STAMP_COLUMNS, "ignored"))
        self.assertEqual(load_comparison_summary(run), (None, loaded["summary"]))
        (run / "comparison_catalog.json").unlink()
        self.assertEqual(load_comparison_summary(run), (None, loaded["summary"]))
        self.assertEqual(list_comparisons(self.root, session, baseline.name), [later, run])

    def test_reads_only_representative_image(self):
        baseline = self.baseline(metadata={"samples": [{}, {}], "aggregate": {"representative_index": 1}},
                                 images=[(".png", PNG), (".jpg", JPEG)])
        (baseline / "sample-0.png").unlink()
        metadata, image = load_baseline_representative(self.root, "P01", baseline.name)
        self.assertEqual(metadata["baseline_id"], baseline.name)
        self.assertEqual(image, JPEG)

    def test_exact_participant_session_and_baseline_isolation(self):
        first, second, other = self.session(), self.session(), self.session("p01")
        baseline, alternate, lower = self.baseline(), self.baseline(), self.baseline("p01")
        self.assertNotEqual(baseline.parent, lower.parent)
        self.assertEqual([b["baseline_id"] for b in list_baselines(self.root, "p01")], [lower.name])
        with self.assertRaises(FileNotFoundError):
            load_baseline(self.root, "p01", baseline.name)
        one = self.comparison(first, baseline.name)
        two = self.comparison(second, baseline.name)
        different = self.comparison(first, alternate.name)
        self.assertEqual(list_comparisons(self.root, first, baseline.name), [one])
        self.assertEqual(list_comparisons(self.root, second, baseline.name), [two])
        self.assertEqual(list_comparisons(self.root, first, alternate.name), [different])
        for session, baseline_id in ((first, lower.name), (other, baseline.name), ("missing", baseline.name)):
            with self.subTest(session=session, baseline=baseline_id):
                with self.assertRaises(FileNotFoundError):
                    self.comparison(session, baseline_id)
                self.assertEqual(list_comparisons(self.root, session, baseline_id), [])

    def test_unsafe_ids_and_non_image_media_are_rejected(self):
        session = self.session()
        baseline = self.baseline()
        for value in ("../outside", r"..\outside", "C:outside", "P01.", "P01:stream"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.baseline(value)
                with self.assertRaises(ValueError):
                    list_baselines(self.root, value)
                with self.assertRaises(ValueError):
                    load_baseline(self.root, "P01", value)
                with self.assertRaises(ValueError):
                    self.comparison(session, value)
                with self.assertRaises(ValueError):
                    list_comparisons(self.root, value, baseline.name)
        for media in (("../x.png", PNG), (".mp4", b"video"), (".png", b"video"), (".webp", b"RIFF1234AVI ")):
            with self.subTest(media=media):
                with self.assertRaises(ValueError):
                    self.baseline(images=[media])
                with self.assertRaises(ValueError):
                    self.comparison(session, baseline.name, image=media)
        self.assertEqual(list_comparisons(self.root, session, baseline.name), [])
        self.assertEqual(list(baseline.parent.iterdir()), [baseline])

    def test_failure_cleans_staging_without_publishing(self):
        session = self.session()
        baseline = self.baseline()
        run = self.comparison(session, baseline.name)
        with self.assertRaises(TypeError):
            self.baseline(landmarks=[{"raw": b"video"}])
        with self.assertRaises(TypeError):
            self.comparison(session, baseline.name, metadata={"raw": b"video"})
        with patch.object(Path, "rename", side_effect=OSError("publish failed")):
            with self.assertRaisesRegex(OSError, "publish failed"):
                self.comparison(session, baseline.name)
        self.assertEqual(list(baseline.parent.iterdir()), [baseline])
        self.assertEqual(list(run.parent.iterdir()), [run])

    def test_publish_retries_a_transient_windows_lock(self):
        rename = Path.rename
        attempts = 0

        def rename_once_unlocked(path, target):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                error = PermissionError("file in use")
                error.winerror = 32
                raise error
            return rename(path, target)

        with patch.object(Path, "rename", rename_once_unlocked):
            baseline = self.baseline()
        self.assertEqual(attempts, 2)
        self.assertEqual(list(baseline.parent.iterdir()), [baseline])

    def test_legacy_sessions_and_analyses_are_unchanged(self):
        session = self.session()
        legacy = save_analysis(self.root, session, summary={"count": 1}, frames=[{"index": 0}],
                               landmarks=[], metadata={}, images={"N": PNG})
        paths = [self.root / session / "session_metadata.json", *legacy.iterdir()]
        before = {p: p.read_bytes() for p in paths}
        baseline = self.baseline()
        self.comparison(session, baseline.name)
        self.assertEqual(list_sessions(self.root)[0]["session_id"], session)
        self.assertEqual(list_analyses(self.root, session), [legacy])
        self.assertEqual(load_analysis(legacy)["summary"], {"count": 1})
        self.assertEqual(before, {p: p.read_bytes() for p in paths})


if __name__ == "__main__":
    unittest.main()
