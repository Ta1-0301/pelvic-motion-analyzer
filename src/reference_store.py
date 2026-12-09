"""Local storage for reference poses and session-scoped comparisons."""

from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import shutil
from tempfile import mkdtemp
from time import sleep
from uuid import uuid4

from .data_export import _is_link, _validate_id, csv_bytes, json_bytes, load_session


_BASELINE_METADATA = "baseline_metadata.json"
_COMPARISON_METADATA = "comparison_metadata.json"
_COMPARISON_CATALOG = "comparison_catalog.json"
_IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}


def _record_id(prefix: str, now: datetime) -> str:
    return f"{prefix}-{now:%Y%m%dT%H%M%S%fZ}-{uuid4().hex}"


def _directory(path: Path, *, create: bool = False) -> Path:
    if _is_link(path):
        raise FileNotFoundError(path)
    if create:
        path.mkdir(exist_ok=True)
    if not path.is_dir():
        raise FileNotFoundError(path)
    return path


def _baseline_parent(root, participant_id, *, create=False) -> Path:
    _validate_id(participant_id, "participant_id")
    root = Path(root)
    if create:
        root.mkdir(parents=True, exist_ok=True)
    parent = _directory(root / "baselines", create=create)
    # Hash the exact ID to avoid case-folding by the filesystem.
    key = sha256(participant_id.encode("ascii")).hexdigest()
    return _directory(parent / key, create=create)


def _read_file(path: Path) -> bytes:
    if _is_link(path) or not path.is_file():
        raise FileNotFoundError(path)
    return path.read_bytes()


def _published(parent: Path, prefix: str, metadata_name: str, *, fallback: str | None = None):
    for path in sorted(parent.iterdir(), reverse=True):
        if path.name.startswith(prefix) and not _is_link(path) and path.is_dir():
            try:
                payload = json.loads(_read_file(path / metadata_name))
            except FileNotFoundError:
                if fallback is None:
                    continue
                try:
                    payload = json.loads(_read_file(path / fallback))
                except FileNotFoundError:
                    continue
            yield path, payload


@contextmanager
def _publish(path: Path):
    pending = Path(mkdtemp(prefix=".pending-", dir=path.parent))
    try:
        yield pending
        for attempt in range(5):
            try:
                pending.rename(path)
                break
            except PermissionError as error:
                # Windows scanners can briefly hold a newly written file open.
                if getattr(error, "winerror", None) not in (5, 32) or attempt == 4:
                    raise
                sleep(0.05 * (attempt + 1))
    finally:
        if pending.exists():
            shutil.rmtree(pending)


def _image_suffix(extension: str) -> str:
    if not isinstance(extension, str) or extension.removeprefix(".").lower() not in _IMAGE_EXTENSIONS:
        raise ValueError("Images must use a JPEG, PNG or WebP extension")
    return "." + extension.removeprefix(".").lower()


def _image(image: tuple[str, bytes]) -> tuple[str, bytes]:
    extension, data = image
    suffix = _image_suffix(extension)
    if isinstance(data, bytes):
        if suffix in {".jpg", ".jpeg"} and data.startswith(b"\xff\xd8\xff"):
            return suffix, data
        if suffix == ".png" and data.startswith(b"\x89PNG\r\n\x1a\n"):
            return suffix, data
        if suffix == ".webp" and data.startswith(b"RIFF") and data[8:12] == b"WEBP":
            return suffix, data
    raise ValueError("Image bytes must match the supplied extension")


def _baseline_metadata(path: Path, participant_id) -> dict:
    _directory(path)
    metadata = json.loads(_read_file(path / _BASELINE_METADATA))
    if metadata.get("participant_id") != participant_id or metadata.get("baseline_id") != path.name:
        raise FileNotFoundError(path)
    return metadata


def save_baseline(root, participant_id, *, metadata: dict, images: list[tuple[str, bytes]],
                  landmarks: list[dict]) -> Path:
    """Save original reference images in the same order as metadata's samples."""
    samples = [_image(image) for image in images]
    if "samples" in metadata and len(metadata["samples"]) != len(samples):
        raise ValueError("Each baseline sample must have one image")
    parent = _baseline_parent(root, participant_id, create=True)
    path = parent / _record_id("baseline", datetime.now(timezone.utc))
    payload = metadata | {"participant_id": participant_id, "baseline_id": path.name,
                          "image_extensions": [suffix for suffix, _ in samples]}
    with _publish(path) as pending:
        for index, (suffix, data) in enumerate(samples):
            (pending / f"sample-{index}{suffix}").write_bytes(data)
        (pending / "landmarks.csv").write_bytes(csv_bytes(landmarks))
        (pending / _BASELINE_METADATA).write_bytes(json_bytes(payload))
    return path


def list_baselines(root, participant_id) -> list[dict]:
    """List published baseline metadata newest first for the exact participant ID."""
    try:
        parent = _baseline_parent(root, participant_id)
    except FileNotFoundError:
        return []
    return [metadata for path, metadata in _published(parent, "baseline-", _BASELINE_METADATA)
            if metadata.get("participant_id") == participant_id
            and metadata.get("baseline_id") == path.name]


def load_baseline(root, participant_id, baseline_id) -> dict:
    """Load baseline metadata and the original image bytes in sample order."""
    _validate_id(baseline_id, "baseline_id")
    path = _baseline_parent(root, participant_id) / baseline_id
    metadata = _baseline_metadata(path, participant_id)
    images = [_read_file(path / f"sample-{index}{_image_suffix(suffix)}")
              for index, suffix in enumerate(metadata["image_extensions"])]
    return {"metadata": metadata, "images": images}


def load_baseline_representative(root, participant_id, baseline_id) -> tuple[dict, bytes]:
    """Read the metadata and only the selected representative image for display."""
    _validate_id(baseline_id, "baseline_id")
    path = _baseline_parent(root, participant_id) / baseline_id
    metadata = _baseline_metadata(path, participant_id)
    index = metadata["aggregate"]["representative_index"]
    suffix = _image_suffix(metadata["image_extensions"][index])
    return metadata, _read_file(path / f"sample-{index}{suffix}")


def _comparison_session(root, session_id, baseline_id) -> tuple[Path, str]:
    _validate_id(baseline_id, "baseline_id")
    session = load_session(root, session_id)
    if session.get("session_id") != session_id:
        raise FileNotFoundError(session_id)
    participant_id = session["participant_id"]
    _baseline_metadata(_baseline_parent(root, participant_id) / baseline_id, participant_id)
    return Path(root) / session_id, participant_id


def _metric_csv(rows: list[dict], stamp: dict) -> bytes:
    fields = dict.fromkeys([*stamp, *(key for row in rows for key in row)])
    return csv_bytes(rows, fields)


def save_comparison(root, session_id, baseline_id, *, metadata: dict, summary: list[dict],
                    frames: list[dict], landmarks: list[dict],
                    image: tuple[str, bytes] | None = None) -> Path:
    """Save typed metrics and CSV exports; only an optional still image is retained."""
    session_path, participant_id = _comparison_session(root, session_id, baseline_id)
    snapshot = _image(image) if image is not None else None
    now = datetime.now(timezone.utc)
    parent = _directory(session_path / "comparisons", create=True)
    path = parent / _record_id("comparison", now)
    stamp = {"participant_id": participant_id, "session_id": session_id, "baseline_id": baseline_id,
             "comparison_id": path.name, "measurement_timestamp": now.isoformat()}
    summary = [row | stamp for row in summary]
    frames = [row | stamp for row in frames]
    payload = {"metadata": metadata | stamp, "summary": summary, "frames": frames,
               "image_extension": snapshot[0] if snapshot is not None else None}
    with _publish(path) as pending:
        (pending / "comparison_summary.csv").write_bytes(_metric_csv(summary, stamp))
        (pending / "comparison_frames.csv").write_bytes(_metric_csv(frames, stamp))
        (pending / "landmarks.csv").write_bytes(csv_bytes(landmarks))
        if snapshot is not None:
            suffix, data = snapshot
            (pending / f"image{suffix}").write_bytes(data)
        (pending / _COMPARISON_METADATA).write_bytes(json_bytes(payload))
        (pending / _COMPARISON_CATALOG).write_bytes(json_bytes({
            "metadata": stamp | {"image_type": metadata.get("image_type")}, "summary": summary,
        }))
    return path


def list_comparisons(root, session_id, baseline_id) -> list[Path]:
    """List newest comparisons for this session and its participant's baseline."""
    try:
        session_path, participant_id = _comparison_session(root, session_id, baseline_id)
        parent = _directory(session_path / "comparisons")
    except FileNotFoundError:
        return []
    paths = []
    for path, payload in _published(parent, "comparison-", _COMPARISON_CATALOG, fallback=_COMPARISON_METADATA):
        metadata = payload["metadata"]
        if (metadata.get("participant_id") == participant_id and metadata.get("session_id") == session_id
                and metadata.get("baseline_id") == baseline_id and metadata.get("comparison_id") == path.name):
            paths.append(path)
    return paths


def load_comparison_summary(path) -> tuple[str | None, list[dict]]:
    """Read lightweight comparison data for cross-photo charts."""
    path = _directory(Path(path))
    try:
        payload = json.loads(_read_file(path / _COMPARISON_CATALOG))
    except FileNotFoundError:
        payload = json.loads(_read_file(path / _COMPARISON_METADATA))
    return payload["metadata"].get("image_type"), payload["summary"]


def load_comparison(path) -> dict:
    """Load typed metrics and, if saved, the original still image bytes."""
    path = _directory(Path(path))
    payload = json.loads(_read_file(path / _COMPARISON_METADATA))
    suffix = payload["image_extension"]
    image = None if suffix is None else _read_file(path / f"image{_image_suffix(suffix)}")
    return {"metadata": payload["metadata"], "summary": payload["summary"],
            "frames": payload["frames"], "image": image}
