from datetime import datetime, timezone
import json

import pytest

from src.data_export import csv_bytes, json_bytes
from src.heart_rate_sync import csv_headers, import_samples, parse_start, summarize, synchronize


START = '2025-01-01T12:00:00+00:00'


def _samples(rows, start=START):
    return import_samples(('elapsed,pulse\n' + rows).encode(), time_column='elapsed',
                          bpm_column='pulse', time_kind='seconds', start_utc=start)


def _frames(*milliseconds):
    return [dict(frame_id=index, video_timestamp_ms=ms, trunk_angle_deg=10,
                 hip_relative_position=0.1) for index, ms in enumerate(milliseconds)]


def test_parse_start_requires_timezone_and_normalizes():
    assert parse_start('2025-01-01T14:00:00+02:00') == datetime(2025, 1, 1, 12, tzinfo=timezone.utc)
    assert parse_start(' 2025-01-01T12:00:00Z ').tzinfo is timezone.utc
    for invalid in ('2025-01-01T12:00:00', '2025-01-01', 'invalid'):
        with pytest.raises(ValueError, match='explicit UTC offset'):
            parse_start(invalid)


def test_csv_header_and_mapping_with_bom_quotes_and_extra_columns():
    data = '\ufeff Pulse ,"Device, note", Time \r\n145,"watch, 1",1500\r\n'.encode()
    assert csv_headers(data) == ['Pulse', 'Device, note', 'Time']
    assert import_samples(data, time_column='Time', bpm_column='Pulse', time_kind='milliseconds',
                          start_utc=parse_start(START)) == [
        dict(timestamp_utc='2025-01-01T12:00:01.500000+00:00', elapsed_seconds=1.5,
             heart_rate_bpm=145, source_type='csv', device_id=None,
             monotonic_received_ns=None, connection_status='imported')
    ]
    with pytest.raises(ValueError, match='distinct CSV'):
        import_samples(data, time_column='Time', bpm_column='missing', time_kind='utc')
    with pytest.raises(ValueError, match='require start_utc'):
        import_samples(data, time_column='Time', bpm_column='Pulse', time_kind='seconds')
    assert _samples('1.25,130\n')[0]['elapsed_seconds'] == 1.25


def test_absolute_uses_first_row_or_explicit_start_and_checks_order():
    data = b't,p\n2025-01-01T14:00:01+02:00,140\n2025-01-01T12:00:04Z,160\n'
    options = dict(time_column='t', bpm_column='p', time_kind='utc')
    samples = import_samples(data, **options)
    assert [sample['elapsed_seconds'] for sample in samples] == [0, 3]
    assert samples[0]['timestamp_utc'] == '2025-01-01T12:00:01+00:00'
    assert [sample['elapsed_seconds'] for sample in import_samples(data, **options, start_utc=START)] == [1, 4]
    with pytest.raises(ValueError, match='CSV line 3'):
        _samples('2,120\n1,121\n')
    with pytest.raises(ValueError, match='CSV line 2'):
        _samples('-1,120\n')
    with pytest.raises(ValueError, match='モック'):
        import_samples(b't,p,source_type\n1,125,mock\n', **(options | dict(time_kind='seconds')), start_utc=START)


@pytest.mark.parametrize('data', [b'\xff,t\n', b't,p\n0,\xff\n', b'"t,p\n', b't,t\n', b't,\n', b''])
def test_invalid_csv_headers(data):
    with pytest.raises(ValueError):
        csv_headers(data)


@pytest.mark.parametrize('rows', ['0,"150\n', '0,150,extra\n', '0\n', '0,NaN\n',
                                  'inf,150\n', '0,0\n', '0,-1\n'])
def test_invalid_reading_rows(rows):
    with pytest.raises(ValueError, match='CSV'):
        _samples(rows)


def test_absolute_csv_rejects_naive_rows_and_allows_header_only():
    with pytest.raises(ValueError, match='CSV line 2.*explicit UTC offset'):
        import_samples(b't,p\n2025-01-01T12:00:00,150\n', time_column='t', bpm_column='p', time_kind='utc')
    assert _samples('') == []


def test_offset_nearest_tolerance_and_deterministic_ties_without_mutation():
    samples = _samples('0,100\n0,110\n2,150\n20,180\n')
    samples.insert(0, samples.pop(2))
    frames = _frames(9500, 500, 1100, 2700, 2701)
    rows = synchronize(frames, samples, video_start_utc=START, manual_offset_ms=500)
    assert [row['frame_id'] for row in rows] == list(range(5))
    assert [row['heart_rate_bpm'] for row in rows] == [None, 100, 150, 150, None]
    assert [row['heart_rate_time_diff_ms'] for row in rows] == [None, -1000, 400, -1200, None]
    assert rows[1]['aligned_timestamp_utc'] == '2025-01-01T12:00:01+00:00'
    assert rows[1]['video_timestamp_ms'] == 500
    assert rows[1]['trunk_angle_deg'] == 10
    assert 'aligned_timestamp_utc' not in frames[1]
    assert samples[1]['timestamp_utc'] == START
    assert json.loads(json_bytes(rows))[0]['heart_rate_bpm'] is None
    assert csv_bytes(rows)


def test_start_override_keeps_original_sample_time():
    samples = _samples('2,123\n', start='2025-01-01T11:00:00Z')
    frames = _frames(2000)
    assert synchronize(frames, samples, video_start_utc=START)[0]['heart_rate_bpm'] is None
    row = synchronize(frames, samples, video_start_utc=START, heart_rate_start_utc=START,
                      tolerance_ms=0)[0]
    assert row['heart_rate_bpm'] == 123
    assert row['heart_rate_aligned_timestamp_utc'] == row['aligned_timestamp_utc']
    assert row['heart_rate_timestamp_utc'] == '2025-01-01T11:00:02+00:00'


@pytest.mark.parametrize('override', [None, START])
def test_known_gaps_block_frames_samples_and_cross_gap_nearest(override):
    samples = _samples('9,90\n11,999\n12,120\n14,140\n', start=START if override is None else '2025-01-01T10:00:00Z')
    gaps = [dict(start_elapsed_seconds=11, end_elapsed_seconds=12),
            dict(start_elapsed_seconds=10, end_elapsed_seconds=11)]
    result = synchronize(_frames(9500, 10000, 11000, 12000, 12100, 12500, 14000), samples,
                         video_start_utc=START, heart_rate_start_utc=override,
                         tolerance_ms=1500, gaps=gaps)
    assert [row['heart_rate_bpm'] for row in result] == [90, None, None, 120, 120, 120, 140]
    # Even when the other side is closer, a candidate on the same side can win.
    result = synchronize(_frames(12100), _samples('9,90\n17,170\n'), video_start_utc=START,
                         tolerance_ms=5000, gaps=gaps)
    assert result[0]['heart_rate_bpm'] == 170


def test_mock_is_opt_in_for_preview_and_never_in_research_stats():
    samples = _samples('0,100\n2,120\n')
    samples.insert(1, dict(samples[0], source_type='mock', heart_rate_bpm=999))
    samples[1].update(timestamp_utc='2025-01-01T12:00:01+00:00', elapsed_seconds=1)
    samples.append(dict(samples[1], source_type='device', is_mock=True, elapsed_seconds=1000))
    frames = _frames(1000)
    assert synchronize(frames, samples, video_start_utc=START, tolerance_ms=0)[0]['heart_rate_bpm'] is None
    preview = synchronize(frames, samples, video_start_utc=START, tolerance_ms=0, include_mock=True)
    assert preview[0]['heart_rate_bpm'] == 999
    assert preview[0]['heart_rate_is_mock'] is True
    stats = summarize(preview + [dict(trunk_angle_deg=999, is_mock=True)], samples)
    assert stats['hr_mean_bpm'] == 110
    assert stats['hr_max_bpm'] == 120
    assert stats['hr_last60s_mean_bpm'] == 110
    assert stats['heart_rate_sample_count'] == 2
    assert stats['trunk_angle_mean_deg'] == 10
    assert stats['heart_rate_coverage'] is None


def test_statistics_use_recording_end_and_occupied_bins_not_matched_frames():
    samples = _samples('0,100\n0.1,120\n30,140\n60,160\n60.1,180\n150,999\n')
    samples.append(dict(elapsed_seconds=-1, heart_rate_bpm=999))
    frames = [dict(trunk_angle_deg=10, hip_relative_position=0.1),
              dict(trunk_angle_deg=20, hip_relative_position=0.3),
              dict(trunk_angle_deg=float('nan'))]
    metrics = summarize(frames, samples, duration_seconds=120, expected_interval_seconds=30)
    assert metrics['heart_rate_sample_count'] == 5
    assert metrics['hr_mean_bpm'] == 140
    assert metrics['hr_max_bpm'] == 180
    assert metrics['hr_last60s_mean_bpm'] == 170
    assert metrics['heart_rate_received_bin_count'] == 3
    assert metrics['heart_rate_expected_bin_count'] == 4
    assert metrics['heart_rate_coverage'] == 0.75
    assert metrics['trunk_angle_mean_deg'] == 15
    assert metrics['trunk_angle_stddev_deg'] == 5
    assert metrics['hip_relative_position_mean'] == pytest.approx(0.2)
    assert metrics['hip_relative_position_stddev'] == pytest.approx(0.1)


def test_summary_handles_empty_end_missing_bpm_and_decimal_bin_boundaries():
    samples = _samples('0,100\n0.3,120\n0.4,130\n')
    metrics = summarize([], samples, duration_seconds=0.4, expected_interval_seconds=0.1)
    assert metrics['heart_rate_received_bin_count'] == 2  # 0.3 and the endpoint share the last bin
    assert metrics['heart_rate_expected_bin_count'] == 4
    samples.append(dict(elapsed_seconds=100, heart_rate_bpm=None))
    assert summarize([], samples)['hr_last60s_mean_bpm'] is None
    empty = summarize([], [], duration_seconds=60, expected_interval_seconds=1)
    assert empty['heart_rate_sample_count'] == 0
    assert empty['hr_mean_bpm'] is None
    assert empty['heart_rate_coverage'] == 0
    assert empty['trunk_angle_stddev_deg'] is None
