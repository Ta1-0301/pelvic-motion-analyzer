"""Local heart-rate exports attached to existing participant sessions.

The caller supplies a trusted storage root and trusted, self-contained graph
HTML. Store-owned paths must not be links. The writer lock coordinates this
store's writers; it does not protect against concurrent external tree edits.
"""

from collections.abc import Mapping
from contextlib import contextmanager
from datetime import datetime, timezone
from html.parser import HTMLParser
import json
from os import fstat
from pathlib import Path
import re
from uuid import uuid4

from .data_export import _is_link, _rows, _validate_id, csv_bytes, json_bytes, load_session
from .reference_store import _directory, _publish, _read_file, _record_id


_RAW_COLUMNS = (
    "participant_id", "session_id", "timestamp_utc", "elapsed_seconds", "heart_rate_bpm",
    "device_id", "monotonic_received_ns", "connection_status", "source_type",
)
_RECORDING_JSON = "heart_rate_recording.json"
_RAW_CSV = "heart_rate_raw.csv"
_SYNC_JSON = "synchronization.json"
_FRAMES_CSV = "synchronized_metrics.csv"
_SUMMARY_CSV = "session_summary.csv"
_GRAPH = "graph.html"
_LANDMARKS = "pose_landmarks.csv"
_HR_FIELD = re.compile(r"(?:^|_)(?:hr|heart_?rate|bpm)(?:_|$)", re.IGNORECASE)


def _opaque_id(value, field):
    _validate_id(value, field)
    # Windows device names are not ordinary children even without extensions.
    if re.fullmatch(r"CON|PRN|AUX|NUL|(?:COM|LPT)[1-9]", value, re.IGNORECASE):
        raise ValueError(f"Invalid {field}: reserved filename")


def _session(root, session_id):
    _opaque_id(session_id, "session_id")
    root = _directory(Path(root))
    metadata = load_session(root, session_id)
    if metadata.get("session_id") != session_id:
        raise FileNotFoundError(root / session_id)
    participant_id = metadata["participant_id"]
    _opaque_id(participant_id, "participant_id")
    return root / session_id, {"participant_id": participant_id, "session_id": session_id}


@contextmanager
def _writer_lock(parent):
    lock = parent / ".writer.lock"
    token = uuid4().hex.encode("ascii")
    # An unsuccessful exclusive open never reaches the cleanup block.
    with lock.open("xb") as stream:
        identity = fstat(stream.fileno())
        try:
            stream.write(token)
            stream.close()  # Windows cannot unlink an open file.
            yield
        finally:
            stream.close()
            try:
                current = lock.stat(follow_symlinks=False)
                if (current.st_dev, current.st_ino) == (identity.st_dev, identity.st_ino):
                    if _read_file(lock) == token:
                        lock.unlink()
            except FileNotFoundError:
                pass


def _store(parent, prefix, build):
    path = parent / _record_id(prefix, datetime.now(timezone.utc))
    # Under the writer lock, never rename over even an incomplete destination.
    if path.exists() or _is_link(path):
        raise FileExistsError(path)
    files = build(path.name)
    with _publish(path) as pending:
        for name, data in files.items():
            (pending / name).write_bytes(data)
    return path


def _load(path, filenames, expected, fields):
    _directory(path)
    for name in filenames[1:]:
        artifact = path / name
        if _is_link(artifact) or not artifact.is_file():
            raise FileNotFoundError(artifact)
    if filenames[0] == _SYNC_JSON:
        graph = path / _GRAPH
        if _is_link(graph) or (graph.exists() and not graph.is_file()):
            raise FileNotFoundError(graph)
    data = json.loads(_read_file(path / filenames[0]))
    if (not isinstance(data, dict) or not isinstance(data.get("metadata"), dict)
            or not all(data["metadata"].get(key) == value for key, value in expected.items())
            or not all(key in data for key in fields)):
        raise FileNotFoundError(path)
    result = {key: data[key] for key in ("metadata", *fields)}
    if filenames[0] == _SYNC_JSON and _LANDMARKS in data["metadata"].get("artifacts", []):
        artifact = path / _LANDMARKS
        if _is_link(artifact) or not artifact.is_file():
            raise FileNotFoundError(artifact)
    return result


def _recording(path, stamp):
    return _load(path, (_RECORDING_JSON, _RAW_CSV), stamp | {"recording_id": path.name},
                 ("samples", "gaps"))


def _sync(path, stamp):
    return _load(path, (_SYNC_JSON, _FRAMES_CSV, _SUMMARY_CSV), stamp | {"sync_id": path.name},
                 ("frames", "summary"))


def _published(parent, prefix, load, stamp):
    paths = []
    for path in sorted(parent.iterdir(), reverse=True):
        if not path.name.startswith(prefix + "-"):
            continue
        try:
            _opaque_id(path.name, f"{prefix}_id")
            load(path, stamp)
        except (FileNotFoundError, ValueError):
            continue
        paths.append(path)
    return paths


def _metadata(metadata):
    if not isinstance(metadata, Mapping):
        raise TypeError("metadata must be a mapping")
    return dict(metadata)


def _table(rows, leading):
    columns = dict.fromkeys([*leading, *(key for row in rows for key in row)])
    return csv_bytes(rows, columns)


def _source_type(rows):
    source = None
    for row in rows:
        value = row.get("source_type")
        if value is None:
            continue
        if not isinstance(value, str) or not value or value != value.strip():
            raise ValueError("source_type must be a nonempty string")
        if value.casefold() == "mock" and value != "mock":
            raise ValueError("Use 'mock' as the mock source_type")
        if source is not None and value != source:
            raise ValueError("Conflicting source_type values")
        source = value
    return source


def _validate_preview(rows, *, mock):
    for row in rows:
        if "mock_preview" in row:
            flag = row["mock_preview"]
            if not isinstance(flag, bool) or flag and not mock:
                raise ValueError("mock_preview must be a boolean and requires a mock source when true")


def _mock_summary(rows):
    for row in rows:
        for key, value in row.items():
            # Accept the same null values as data_export plus empty strings.
            metric = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", key).replace("-", "_")
            if _HR_FIELD.search(metric):
                if value != "" and json_bytes(value) != b"null\n":
                    raise ValueError("Mock previews must have empty heart-rate summary fields")
                row[key] = None


class _GraphAssets(HTMLParser):
    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if (tag == "base" or "src" in attrs or "srcset" in attrs
                or tag == "link" and "href" in attrs):
            raise ValueError("graph_html must embed its assets, including Plotly.js")


def _graph_bytes(graph_html):
    if isinstance(graph_html, bytes):
        graph_html = graph_html.decode("utf-8")
    if not isinstance(graph_html, str):
        raise TypeError("graph_html must be HTML text or UTF-8 bytes")
    _GraphAssets().feed(graph_html)
    return graph_html.encode("utf-8")


def save_recording(root, session_id, *, metadata, samples, gaps) -> Path:
    """Publish a new raw recording. Callers mark simulated sources as 'mock'."""
    session, stamp = _session(root, session_id)
    metadata = _metadata(metadata)
    samples, gaps = _rows(samples), _rows(gaps)
    source = _source_type([metadata, *samples, *gaps])
    _validate_preview([metadata, *samples, *gaps], mock=source == "mock")
    source_stamp = {} if source is None else {"source_type": source}
    samples = [row | stamp | source_stamp for row in samples]
    gaps = [row | stamp for row in gaps]

    def build(recording_id):
        return {
            _RAW_CSV: _table(samples, _RAW_COLUMNS),
            _RECORDING_JSON: json_bytes({
                "metadata": metadata | stamp | source_stamp | {"recording_id": recording_id},
                "samples": samples,
                "gaps": gaps,
            }),
        }

    parent = _directory(session / "heart-rate", create=True)
    with _writer_lock(parent):
        return _store(parent, "recording", build)


def list_recordings(root, session_id) -> list[Path]:
    """List completed recordings newest first, or [] for a missing session."""
    try:
        session, stamp = _session(root, session_id)
        parent = _directory(session / "heart-rate")
    except FileNotFoundError:
        return []
    return _published(parent, "recording", _recording, stamp)


def load_recording(root, session_id, recording_id) -> dict:
    """Load typed recording data for an exact session and recording ID."""
    _opaque_id(recording_id, "recording_id")
    session, stamp = _session(root, session_id)
    return _recording(_directory(session / "heart-rate") / recording_id, stamp)


def _linked_recording(root, session_id, recording_id):
    _opaque_id(recording_id, "recording_id")
    session, stamp = _session(root, session_id)
    parent = _directory(session / "heart-rate")
    path = parent / recording_id
    recording = _recording(path, stamp)
    return path, stamp | {"recording_id": recording_id}, recording["metadata"]


def save_sync(root, session_id, recording_id, *, metadata, frames, summary, graph_html=None, landmarks=None) -> Path:
    """Publish a linked sync; a mock sync requires a flagged, HR-empty summary.

    Supply graph HTML rendered with inline Plotly.js, e.g. Plotly's
    ``figure.to_html(full_html=True, include_plotlyjs=True)``. The file name
    is fixed; graph content is not sanitized and must come from trusted code.
    """
    recording, stamp, raw = _linked_recording(root, session_id, recording_id)
    metadata = _metadata(metadata)
    frames = _rows(frames)
    summary_rows = _rows(summary)
    source = _source_type([raw, metadata, *frames, *summary_rows])
    mock = raw.get("source_type") == "mock"
    if source == "mock" and not mock:
        raise ValueError("A sync cannot relabel its recording as mock")
    _validate_preview([metadata, *frames, *summary_rows], mock=mock)
    source_stamp = {} if source is None else {"source_type": source}
    if mock:
        if (metadata.get("mock_preview") is False
                or any(row.get("mock_preview") is False for row in summary_rows)
                or not (metadata.get("mock_preview") is True or (
                    summary_rows and all(row.get("mock_preview") is True for row in summary_rows)
                ))):
            raise ValueError("Mock synchronizations require mock_preview=True")
        _mock_summary(summary_rows)
        source_stamp["mock_preview"] = True
    graph = None if graph_html is None else _graph_bytes(graph_html)
    points = [] if landmarks is None else _rows(landmarks)
    metadata['artifacts'] = ([_GRAPH] if graph is not None else []) + ([_LANDMARKS] if points else [])

    def build(sync_id):
        ids = stamp | {"sync_id": sync_id}
        tagged_frames = [row | ids | source_stamp for row in frames]
        tagged_summary = [row | ids | source_stamp for row in summary_rows]
        data = {
            _FRAMES_CSV: _table(tagged_frames, ids),
            _SUMMARY_CSV: _table(tagged_summary, ids),
            _SYNC_JSON: json_bytes({
                "metadata": metadata | ids | source_stamp,
                "frames": tagged_frames,
                "summary": tagged_summary[0] if isinstance(summary, Mapping) else tagged_summary,
            }),
        }
        if graph is not None:
            data[_GRAPH] = graph
        if points:
            data[_LANDMARKS] = _table([point | ids for point in points], ids)
        return data

    with _writer_lock(recording.parent):
        parent = _directory(recording / "syncs", create=True)
        return _store(parent, "sync", build)


def list_syncs(root, session_id, recording_id) -> list[Path]:
    """List completed syncs for this recording newest first."""
    try:
        recording, stamp, _ = _linked_recording(root, session_id, recording_id)
        parent = _directory(recording / "syncs")
    except FileNotFoundError:
        return []
    return _published(parent, "sync", _sync, stamp)


def load_sync(root, session_id, recording_id, sync_id) -> dict:
    """Load typed sync data, verifying its session and recording linkage."""
    _opaque_id(sync_id, "sync_id")
    recording, stamp, _ = _linked_recording(root, session_id, recording_id)
    return _sync(_directory(recording / "syncs") / sync_id, stamp)
