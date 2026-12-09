import csv
from datetime import date
import io
import json
from pathlib import Path
import tempfile
import unittest

from src.data_export import (
    create_session,
    csv_bytes,
    json_bytes,
    list_analyses,
    list_sessions,
    load_analysis,
    load_session,
    save_analysis,
)


def read_csv(data):
    return list(csv.reader(io.StringIO(data.decode("utf-8-sig"), newline="")))


class DownloadTests(unittest.TestCase):
    def test_csv_headers_missing_values_and_untrusted_text(self):
        data = csv_bytes([
            {"@note": " \t=1+1", "angle": -2.5, "label": '右, "前"\n後'},
            {"@note": "+1", "angle": float("nan"), "valid": False},
            {"@note": "\ntext", "angle": None},
        ])
        self.assertTrue(data.startswith(b"\xef\xbb\xbf"))
        self.assertEqual(read_csv(data), [
            ["'@note", "angle", "label", "valid"],
            ["' \t=1+1", "-2.5", '右, "前"\n後', ""],
            ["'+1", "", "", "False"],
            ["'\ntext", "", "", ""],
        ])
        self.assertEqual(read_csv(csv_bytes([], ["frame", "angle"])), [["frame", "angle"]])
        self.assertEqual(read_csv(csv_bytes({"a": 1, "b": 2}, ["b", "a"])),
                         [["b", "a"], ["2", "1"]])

    def test_json_nested_missing_values(self):
        data = json_bytes({"note": "測定", "values": [float("nan"), None, float("inf"),
                                                    float("-inf"), 0, False, "001"]})
        self.assertIn("測定", data.decode("utf-8"))
        self.assertEqual(json.loads(data), {"note": "測定", "values": [None] * 4 + [0, False, "001"]})


class LocalExportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "measurements"

    def create_session(self):
        return create_session(self.root, "P_001", date(2026, 12, 2), {"notes": "=trial"})

    def test_sessions_are_distinct_and_reloadable(self):
        self.assertEqual(list_sessions(self.root), [])
        first, second = self.create_session(), self.create_session()
        self.assertNotEqual(first["session_id"], second["session_id"])
        self.assertEqual(first["participant_id"], "P_001")
        self.assertEqual(first["measurement_date"], "2026-12-02")
        self.assertEqual(first["conditions"], {"notes": "=trial"})
        self.assertEqual(load_session(self.root, first["session_id"]), first)
        self.assertEqual(list_sessions(self.root), [second, first])
        self.assertEqual(list_analyses(self.root, first["session_id"]), [])

    def test_multiple_runs_exact_files_and_typed_round_trip(self):
        session_id = self.create_session()["session_id"]
        png = b"\x89PNG\r\n\x1a\n"  # Only the signature is inspected by the exporter.
        run = save_analysis(
            self.root, session_id,
            summary={"count": 2, "valid": False, "note": "=trial", "median": float("nan")},
            frames=iter([{"index": 0, "angle": -1.25}, {"index": 1, "angle": None}]),
            landmarks=[{"frame": 0, "x": 0.0, "y": float("inf")}],
            metadata={"code": "001", "missing": None}, images={"A": png},
        )
        later = save_analysis(self.root, session_id, summary=[{"count": 0}], frames=[],
                              landmarks=[], metadata={})
        self.assertEqual(list_analyses(self.root, session_id), [later, run])
        self.assertEqual({p.name for p in run.iterdir()}, {
            "landmarks.csv", "posture_summary.csv", "posture_frames.csv", "session_metadata.json", "A.png",
        })
        self.assertEqual(read_csv((run / "landmarks.csv").read_bytes()),
                         [["frame", "x", "y"], ["0", "0.0", ""]])
        self.assertEqual(read_csv((run / "posture_summary.csv").read_bytes())[1],
                         ["2", "False", "'=trial", ""])
        self.assertEqual(read_csv((run / "posture_frames.csv").read_bytes()),
                         [["index", "angle"], ["0", "-1.25"], ["1", ""]])
        data = load_analysis(run)
        self.assertEqual(data, {
            "summary": {"count": 2, "valid": False, "note": "=trial", "median": None},
            "frames": [{"index": 0, "angle": -1.25}, {"index": 1, "angle": None}],
            "metadata": {"code": "001", "missing": None},
            "images": {"A": run / "A.png"},
        })
        self.assertIs(type(data["summary"]["count"]), int)
        self.assertIs(type(data["summary"]["valid"]), bool)
        self.assertEqual(data["images"]["A"].read_bytes(), png)
        self.assertEqual(load_analysis(later), {
            "summary": [{"count": 0}], "frames": [], "metadata": {}, "images": {},
        })

    def test_missing_data_and_unpublished_runs(self):
        self.assertEqual(list_analyses(self.root, "missing"), [])
        with self.assertRaises(FileNotFoundError):
            load_session(self.root, "missing")
        with self.assertRaises(FileNotFoundError):
            load_analysis(self.root / "missing")
        args = dict(summary=None, frames=None, landmarks=None, metadata=None)
        with self.assertRaises(FileNotFoundError):
            save_analysis(self.root, "missing", **args)
        session_id = self.create_session()["session_id"]
        (self.root / session_id / "run-unpublished").mkdir()
        run = save_analysis(self.root, session_id, **args)
        self.assertEqual(list_analyses(self.root, session_id), [run])
        self.assertEqual(load_analysis(run), {"summary": [], "frames": [], "metadata": None, "images": {}})
        for table in run.glob("*.csv"):
            self.assertEqual(read_csv(table.read_bytes()), [])

    def test_unsafe_ids_and_images_are_rejected(self):
        session_id = self.create_session()["session_id"]
        args = dict(summary={}, frames=[], landmarks=[], metadata={})
        for unsafe in ("..", "../outside", r"..\outside", "/outside", "C:outside", "=1"):
            with self.subTest(unsafe=unsafe):
                with self.assertRaises(ValueError):
                    load_session(self.root, unsafe)
                with self.assertRaises(ValueError):
                    create_session(self.root, unsafe, "2026-12-02", None)
                with self.assertRaises(ValueError):
                    save_analysis(self.root, unsafe, **args)
        for images in ({"../outside": b"x"}, {"N": b"not PNG"}):
            with self.assertRaises(ValueError):
                save_analysis(self.root, session_id, images=images, **args)
        with self.assertRaises(TypeError):
            save_analysis(self.root, session_id, **(args | {"landmarks": [{"raw": b"video"}]}))
        self.assertEqual(list(self.root.joinpath(session_id).iterdir()),
                         [self.root / session_id / "session_metadata.json"])


if __name__ == "__main__":
    unittest.main()
