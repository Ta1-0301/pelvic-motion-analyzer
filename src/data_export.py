"""Local, anonymous Phase 1 measurement storage and download serialization.

CSV is for export; the run's JSON stores typed summary and frame values for
reloading. Only explicitly supplied N/A/P PNG snapshots are saved as media.
"""

from collections.abc import Mapping
import csv
from datetime import date, datetime, timezone
import io
import json
import math
from numbers import Integral, Real
from pathlib import Path
import re
import shutil
from uuid import uuid4


_METADATA = "session_metadata.json"
_IMAGE_LABELS = ("N", "A", "P")
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")
_FORMULA_PREFIXES = ("=", "+", "-", "@", "＝", "＋", "－", "＠")


def _json_value(value):
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("JSON object keys must be strings")
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    raise TypeError(f"Cannot export {type(value).__name__} as JSON")


def json_bytes(metadata) -> bytes:
    """Encode UTF-8 JSON, converting missing/non-finite numbers to null."""
    return (json.dumps(_json_value(metadata), ensure_ascii=False, allow_nan=False,
                       indent=2) + "\n").encode("utf-8")


def _csv_cell(value):
    value = _json_value(value)
    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False, allow_nan=False)
    if isinstance(value, str):
        trimmed = value.lstrip()
        leading = value[:len(value) - len(trimmed)]
        if trimmed.startswith(_FORMULA_PREFIXES) or any(c in leading for c in "\t\r\n"):
            return "'" + value
    return value


def _rows(rows) -> list[dict]:
    if rows is None:
        return []
    if isinstance(rows, Mapping):
        rows = (rows,)
    result = []
    for row in rows:
        if not isinstance(row, Mapping) or not all(isinstance(key, str) for key in row):
            raise TypeError("CSV rows must be mappings with string column names")
        result.append(dict(row))
    return result


def csv_bytes(rows, columns=None) -> bytes:
    """Encode mappings as Excel-friendly CSV; missing values are blank.

    By default, columns follow first appearance across all rows. Pass columns
    explicitly to select/order fields or include headers for an empty table.
    """
    records = _rows(rows)
    fields = (list(dict.fromkeys(key for row in records for key in row))
              if columns is None else list(columns))
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    if fields:
        writer.writerow([_csv_cell(field) for field in fields])
        writer.writerows([_csv_cell(row.get(field)) for field in fields] for row in records)
    return stream.getvalue().encode("utf-8-sig")


def _validate_id(value, field):
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError(f"Invalid {field}: use an ASCII letter or digit followed by letters, digits, '_' or '-'")


def _is_link(path: Path) -> bool:
    return path.is_symlink() or getattr(path, "is_junction", lambda: False)()


def _read_metadata(path: Path) -> dict:
    if _is_link(path) or not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _new_directory(parent: Path, prefix: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    while True:
        path = parent / f"{prefix}-{stamp}-{uuid4().hex}"
        try:
            path.mkdir(mode=0o700)
        except FileExistsError:
            continue
        return path


def _publish_metadata(path: Path, data: bytes) -> None:
    # A directory becomes listable only once all its files are fully written.
    pending = path / ".metadata.tmp"
    pending.write_bytes(data)
    pending.rename(path / _METADATA)


def create_session(root, participant_id, measurement_date, conditions) -> dict:
    """Create a local session. Use an anonymous participant code, not a name."""
    _validate_id(participant_id, "participant_id")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = _new_directory(root, "session")
    try:
        metadata = _json_value({
            "session_id": path.name,
            "participant_id": participant_id,
            "measurement_date": measurement_date,
            "conditions": conditions,
        })
        _publish_metadata(path, json_bytes(metadata))
    except Exception:
        shutil.rmtree(path)
        raise
    return metadata


def _session_path(root, session_id) -> Path:
    _validate_id(session_id, "session_id")
    path = Path(root) / session_id
    if _is_link(path) or not path.is_dir():
        raise FileNotFoundError(path)
    return path


def _published_children(parent: Path, prefix: str) -> list[Path]:
    if not parent.exists():
        return []
    return sorted(
        (path for path in parent.iterdir()
         if path.name.startswith(prefix) and not _is_link(path) and path.is_dir()
         and not _is_link(path / _METADATA) and (path / _METADATA).is_file()),
        reverse=True,
    )


def list_sessions(root) -> list[dict]:
    """List completed sessions, newest first by generated ID."""
    return [_read_metadata(path / _METADATA)
            for path in _published_children(Path(root), "session-")]


def load_session(root, session_id) -> dict:
    """Load session metadata; raise FileNotFoundError for a missing session."""
    return _read_metadata(_session_path(root, session_id) / _METADATA)


def save_analysis(root, session_id, *, summary, frames, landmarks, metadata, images=None) -> Path:
    """Save a new run without replacing prior runs.

    Tables accept mappings or iterables of mappings. Summary keeps its shape
    (mapping or list of rows) and frames reload as a list of rows. Missing
    tables export as empty CSVs. The optional image mapping accepts only
    caller-selected PNG snapshots keyed by N, A or P.
    """
    session = _session_path(root, session_id)
    _read_metadata(session / _METADATA)
    snapshots = {} if images is None else dict(images)
    for label, data in snapshots.items():
        if label not in _IMAGE_LABELS:
            raise ValueError("Image labels must be N, A or P")
        if not isinstance(data, bytes) or not data.startswith(_PNG_SIGNATURE):
            raise ValueError("Images must be PNG bytes")

    summary = dict(summary) if isinstance(summary, Mapping) else _rows(summary)
    frames = _rows(frames)
    payload = json_bytes({"summary": summary, "frames": frames, "metadata": metadata})
    run = _new_directory(session, "run")
    try:
        for name, rows in (("landmarks.csv", landmarks), ("posture_summary.csv", summary),
                           ("posture_frames.csv", frames)):
            (run / name).write_bytes(csv_bytes(rows))
        for label, data in snapshots.items():
            (run / f"{label}.png").write_bytes(data)
        _publish_metadata(run, payload)
    except Exception:
        shutil.rmtree(run)
        raise
    return run


def list_analyses(root, session_id) -> list[Path]:
    """List completed runs newest first, or [] for a nonexistent session."""
    try:
        session = _session_path(root, session_id)
        _read_metadata(session / _METADATA)
    except FileNotFoundError:
        return []
    return _published_children(session, "run-")


def load_analysis(path) -> dict:
    """Load typed analysis data; 'images' maps saved labels to paths (or {})."""
    path = Path(path)
    if _is_link(path):
        raise FileNotFoundError(path)
    data = _read_metadata(path / _METADATA)
    images = {}
    for label in _IMAGE_LABELS:
        image = path / f"{label}.png"
        if not _is_link(image) and image.is_file():
            images[label] = image
    return {"summary": data["summary"], "frames": data["frames"],
            "metadata": data["metadata"], "images": images}
