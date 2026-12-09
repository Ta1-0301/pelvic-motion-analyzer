"""Import HR CSVs, match video frames to readings, and summarize recorded data."""

from bisect import bisect_left, bisect_right
import csv
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from io import StringIO
import math
from statistics import fmean, pstdev


def parse_start(text: str) -> datetime:
    """Parse an ISO datetime with an explicit UTC offset and normalize to UTC."""
    if not isinstance(text, str):
        raise ValueError('expected an ISO datetime with an explicit UTC offset')
    return _as_utc(text)


def _as_utc(value: str | datetime) -> datetime:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.strip())
        except ValueError as exc:
            raise ValueError('expected an ISO datetime with an explicit UTC offset') from exc
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError('expected an ISO datetime with an explicit UTC offset')
    return value.astimezone(timezone.utc)


def _csv_rows(data):
    try:
        reader = csv.reader(StringIO(data.decode('utf-8-sig'), newline=''), strict=True)
        for row in reader:
            if row:
                yield reader.line_num, row
    except (UnicodeDecodeError, csv.Error) as exc:
        raise ValueError(f'invalid UTF-8 CSV: {exc}') from exc


def _headers(rows):
    _, row = next(rows, (0, []))
    headers = [name.strip() for name in row]
    if not headers or any(not name for name in headers) or len(set(headers)) != len(headers):
        raise ValueError('CSV must have non-empty, unique column headers')
    return headers


def csv_headers(data: bytes) -> list[str]:
    """Return trimmed headers from a UTF-8 CSV (an optional BOM is accepted)."""
    return _headers(_csv_rows(data))


def _finite(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _number(value, name, *, minimum=None):
    number = _finite(value)
    if number is None or (minimum is not None and number < minimum):
        raise ValueError(f'{name} must be finite' + (f' and >= {minimum}' if minimum is not None else ''))
    return number


def import_samples(
    data: bytes, *, time_column: str, bpm_column: str, time_kind: str,
    start_utc: str | datetime | None = None,
) -> list[dict]:
    """Import readings in CSV order; malformed rows fail rather than disappearing.

    Absolute timestamps use the supplied start or the first row as elapsed zero.
    Relative timestamps require a start. No device or receive clock is inferred.
    """
    if time_kind not in ('utc', 'seconds', 'milliseconds'):
        raise ValueError('time_kind must be utc, seconds, or milliseconds')
    start = _as_utc(start_utc) if start_utc is not None else None
    if time_kind != 'utc' and start is None:
        raise ValueError('relative timestamps require start_utc')
    rows = _csv_rows(data)
    headers = _headers(rows)
    if time_column == bpm_column or time_column not in headers or bpm_column not in headers:
        raise ValueError('choose distinct CSV time and BPM columns from the headers')
    time_index, bpm_index = headers.index(time_column), headers.index(bpm_column)
    samples = []
    tags = {name.casefold(): i for i, name in enumerate(headers)}
    for line, row in rows:
        if len(row) != len(headers):
            raise ValueError(f'CSV line {line}: expected {len(headers)} columns, got {len(row)}')
        try:
            if any(row[tags[tag]].strip().casefold() in markers for tag, markers in (
                    ('source_type', {'mock'}), ('is_mock', {'true', '1', 'yes'}),
                    ('heart_rate_is_mock', {'true', '1', 'yes'}), ('mock_preview', {'true', '1', 'yes'})) if tag in tags):
                raise ValueError('モックのCSVは実測データとして取り込めません。')
            bpm = _number(row[bpm_index], 'BPM', minimum=0)
            if bpm == 0:
                raise ValueError('BPM must be positive')
            if time_kind == 'utc':
                timestamp = parse_start(row[time_index])
                if start is None:
                    start = timestamp
                elapsed = (timestamp - start).total_seconds()
            else:
                elapsed = _number(row[time_index], 'elapsed time')
                if time_kind == 'milliseconds':
                    elapsed /= 1000
                timestamp = start + timedelta(seconds=elapsed)
            if elapsed < 0 or (samples and elapsed < samples[-1]['elapsed_seconds']):
                raise ValueError('時刻は開始以降で、昇順に並べてください。')
        except (ValueError, OverflowError) as exc:
            raise ValueError(f'CSV line {line}: {exc}') from exc
        samples.append(dict(timestamp_utc=timestamp.isoformat(), elapsed_seconds=elapsed,
                            heart_rate_bpm=bpm, source_type='csv', device_id=None,
                            monotonic_received_ns=None, connection_status='imported'))
    return samples


def _is_mock(row):
    return row.get('source_type') == 'mock' or row.get('is_mock') is True


def _bpm(row):
    number = _finite(row.get('heart_rate_bpm'))
    return number if number is not None and number > 0 else None


def _gap_intervals(gaps):
    intervals = []
    for gap in gaps:
        left = _number(gap.get('start_elapsed_seconds'), 'gap start')
        right = _number(gap.get('end_elapsed_seconds'), 'gap end')
        if right < left:
            raise ValueError('gap end must not precede gap start')
        if right > left:
            intervals.append((left, right))
    merged = []
    for left, right in sorted(intervals):
        if merged and left <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], right))
        else:
            merged.append((left, right))
    return merged


def synchronize(
    frames, samples, *, video_start_utc, heart_rate_start_utc=None,
    manual_offset_ms=0, tolerance_ms=1200, gaps=(), include_mock=False,
) -> list[dict]:
    """Match each frame independently, preserving order and not interpolating.

    A positive offset shifts the video later: aligned frame UTC is video start
    plus frame milliseconds plus offset. An HR start override maps each reading
    to HR start plus elapsed time, without replacing its original timestamp.
    Without an override, matching uses original UTC and gaps are anchored to
    the first usable sample's UTC minus its elapsed time. Gap bounds are
    half-open: neither frame nor sample can be inside a gap or cross one;
    a sample at the end can be the first recovered reading.

    Tolerance is inclusive. Ties prefer earlier UTC, then first input reading.
    The signed difference is effective sample UTC minus aligned frame UTC, in
    milliseconds. Unmatched sample fields are None. Mock matching is preview
    only, enabled by include_mock=True (source_type='mock' or is_mock=True).
    """
    video_start = _as_utc(video_start_utc)
    hr_start = _as_utc(heart_rate_start_utc) if heart_rate_start_utc is not None else None
    offset = _number(manual_offset_ms, 'manual_offset_ms')
    tolerance = _number(tolerance_ms, 'tolerance_ms', minimum=0) / 1000
    intervals = _gap_intervals(gaps)
    gap_anchor = hr_start
    readings = {}
    for sample in samples:
        if _is_mock(sample) and not include_mock:
            continue
        bpm = _bpm(sample)
        if bpm is None:
            continue
        raw_timestamp = sample.get('timestamp_utc')
        original = _as_utc(raw_timestamp)
        effective = original
        if hr_start is not None or (intervals and gap_anchor is None):
            elapsed = timedelta(seconds=_number(sample.get('elapsed_seconds'), 'sample elapsed_seconds'))
            if hr_start is not None:
                effective = hr_start + elapsed
            else:
                gap_anchor = original - elapsed
        readings.setdefault(effective, (bpm, raw_timestamp if isinstance(raw_timestamp, str)
                                        else original.isoformat(), sample.get('source_type'), _is_mock(sample)))

    gap_starts, gap_ends = [], []
    if gap_anchor is not None:
        for left, right in intervals:
            gap_starts.append(gap_anchor + timedelta(seconds=left))
            gap_ends.append(gap_anchor + timedelta(seconds=right))

    def segment(timestamp):
        index = bisect_right(gap_starts, timestamp)
        return None if index and timestamp < gap_ends[index - 1] else index

    times = sorted(timestamp for timestamp in readings if segment(timestamp) is not None)
    result = []
    for frame in frames:
        frame_ms = _number(frame.get('video_timestamp_ms'), 'video_timestamp_ms')
        target = video_start + timedelta(milliseconds=frame_ms + offset)
        row = dict(frame, aligned_timestamp_utc=target.isoformat(), heart_rate_bpm=None,
                   heart_rate_time_diff_ms=None, heart_rate_timestamp_utc=None,
                   heart_rate_aligned_timestamp_utc=None, heart_rate_source_type=None,
                   heart_rate_is_mock=None)
        frame_segment = segment(target)
        if frame_segment is not None:
            index = bisect_left(times, target)
            neighbors = times[max(0, index - 1):index + 1]
            nearest = min((time for time in neighbors if segment(time) == frame_segment),
                          key=lambda time: (abs(time - target), time), default=None)
            if nearest is not None:
                difference = (nearest - target).total_seconds()
                if abs(difference) <= tolerance:
                    bpm, original, source, mock = readings[nearest]
                    row.update(heart_rate_bpm=bpm, heart_rate_time_diff_ms=difference * 1000,
                               heart_rate_timestamp_utc=original, heart_rate_aligned_timestamp_utc=nearest.isoformat(),
                               heart_rate_source_type=source, heart_rate_is_mock=mock)
        result.append(row)
    return result


def summarize(frames, samples, *, duration_seconds=None, expected_interval_seconds=None) -> dict:
    """Compute research stats from original readings and the supplied pose frames.

    HR uses non-mock samples in the closed elapsed interval [0, duration]. If
    duration is omitted, the latest non-mock sample time is the end, even if
    its BPM is missing. Last-60s uses that same end, not the last valid BPM.
    Pose stats use finite values in the supplied non-mock frames (already
    selected by the caller) and population standard deviations.

    Coverage is the fraction of elapsed cadence bins with at least one valid
    reading, not the fraction of video frames matched. There are ceil(end /
    cadence) bins from zero, with a partial final bin allowed; a reading at
    the exact end is assigned to the final bin. Coverage and bin counts are
    None when cadence or a positive recording span is unknown.
    """
    end = None if duration_seconds is None else _number(duration_seconds, 'duration_seconds', minimum=0)
    cadence = None
    if expected_interval_seconds is not None:
        cadence = _number(expected_interval_seconds, 'expected_interval_seconds', minimum=0)
        if cadence == 0:
            raise ValueError('expected_interval_seconds must be positive')

    elapsed_bpms = []
    latest = None
    for sample in samples:
        if _is_mock(sample):
            continue
        elapsed = _finite(sample.get('elapsed_seconds'))
        if elapsed is None or elapsed < 0 or (end is not None and elapsed > end):
            continue
        latest = elapsed if latest is None else max(latest, elapsed)
        bpm = _bpm(sample)
        if bpm is not None:
            elapsed_bpms.append((elapsed, bpm))
    if end is None:
        end = latest
    values = [bpm for _, bpm in elapsed_bpms]
    last60 = [bpm for elapsed, bpm in elapsed_bpms if elapsed >= end - 60] if end is not None else []
    expected_bins = received_bins = coverage = None
    if cadence is not None and end is not None and end > 0:
        # Decimal strings keep values like 0.3 on the 0.1-second bin boundary.
        step = Decimal(str(cadence))
        expected_bins = math.ceil(Decimal(str(end)) / step)
        received_bins = len({min(int(Decimal(str(elapsed)) / step), expected_bins - 1)
                             for elapsed, _ in elapsed_bpms})
        coverage = received_bins / expected_bins
    result = dict(hr_mean_bpm=fmean(values) if values else None,
                  hr_max_bpm=max(values, default=None),
                  hr_last60s_mean_bpm=fmean(last60) if last60 else None,
                  heart_rate_sample_count=len(values), heart_rate_coverage=coverage,
                  heart_rate_received_bin_count=received_bins, heart_rate_expected_bin_count=expected_bins)

    pose = [frame for frame in frames if not _is_mock(frame)]
    for metric, label, unit in (('trunk_angle_deg', 'trunk_angle', '_deg'),
                                ('hip_relative_position', 'hip_relative_position', ''),
                                ('hip_displacement_percent', 'hip_displacement', '_percent'),
                                ('pelvic_obliquity_deg', 'pelvic_obliquity', '_deg'),
                                ('pelvic_angle_deg', 'pelvic_angle', '_deg')):
        values = [value for frame in pose if (value := _finite(frame.get(metric))) is not None]
        result[f'{label}_mean{unit}'] = fmean(values) if values else None
        result[f'{label}_stddev{unit}'] = pstdev(values) if values else None
    return result
