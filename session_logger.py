"""Versioned per-view sessions. New schema coexists with legacy data_logger.py."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import time
import uuid

import cv2

from form_analyzer import FRONT_METRICS, SIDE_METRICS

COMMON = ('participant_id', 'trial_group_id', 'session_id', 'view_mode', 'timestamp',
          'timestamp_ms', 'elapsed_time_s', 'treadmill_speed_kmh', 'detection_valid', 'fps', 'sample_index', 'step_index')


def safe_id(value):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', value):
        raise ValueError('IDs must be 1-80 ASCII letters/digits/underscore/hyphen (no paths)')
    return value


class RunningStats:
    def __init__(self):
        self.count, self.total, self.minimum, self.maximum = 0, 0., None, None

    def add(self, value):
        if not math.isfinite(value):
            return
        self.count += 1
        self.total += value
        self.minimum = value if self.minimum is None else min(self.minimum, value)
        self.maximum = value if self.maximum is None else max(self.maximum, value)

    @property
    def mean(self):
        return self.total/self.count if self.count else None

    @property
    def rom(self):
        return self.maximum-self.minimum if self.count else None

    def summary(self):
        return dict(count=self.count, mean=self.mean, minimum=self.minimum, maximum=self.maximum, rom=self.rom)


def unit_for(metric):
    return 'deg' if metric.endswith('_deg') else 'normalized'


class SessionLogger:
    def __init__(self, output_dir, confidence=.5):
        self.output_dir = Path(output_dir)
        self.confidence = confidence
        self.files = []
        self.video = None
        self.path = None
        self.reset()

    @property
    def active(self):
        return bool(self.files)

    @property
    def primary(self):
        return 'pelvic_obliquity_abs_deg' if self.mode == 'front' else 'trunk_lean_deg'

    @property
    def mean(self):
        return self.stats.get(self.primary, RunningStats()).mean

    @property
    def maximum(self):
        return self.stats.get(self.primary, RunningStats()).maximum

    def reset(self):
        if self.active:
            raise RuntimeError('Save session before reset')
        self.mode = 'front'
        self.rows = self.valid_count = 0
        self.elapsed_s = 0.
        self.origin_ms = None
        self.stats = {}
        self.metadata = {}
        self.step_index = 0
        self.step_stats = RunningStats()
        self.step_start_s = 0.
        self.step_rows = 0
        self.left_drop, self.right_drop = RunningStats(), RunningStats()

    def start(self, configuration):
        if self.active:
            raise RuntimeError('Session already active')
        self.reset()
        self.mode = configuration.get('view_mode', 'front')
        if self.mode not in ('front', 'side'):
            raise ValueError('Invalid view mode')
        self.metrics = FRONT_METRICS if self.mode == 'front' else SIDE_METRICS
        participant = safe_id(configuration.get('participant_id', 'anonymous'))
        trial = safe_id(configuration.get('trial_group_id', 'ungrouped'))
        session_id = f'{datetime.now():%Y%m%d_%H%M%S_%f}_{uuid.uuid4().hex[:8]}'
        self.path = self.output_dir / participant / trial / self.mode / session_id
        self.path.mkdir(parents=True, exist_ok=False)
        host_before = time.perf_counter_ns()
        wall_ns = time.time_ns()
        host_after = time.perf_counter_ns()
        self.metadata = {
            'schema_version': 2, 'participant_id': participant, 'trial_group_id': trial,
            'session_id': session_id, 'view_mode': self.mode,
            'session_name': configuration.get('session_name', ''),
            'session_started_utc': datetime.now(timezone.utc).isoformat(),
            'clock_anchor': {'unix_time_ns': wall_ns, 'host_monotonic_ms': (host_before + host_after)/2e6},
            'configuration': dict(configuration), 'events': [],
            'units': {metric: unit_for(metric) for metric in self.metrics},
            'landmark_coordinates': 'original unmirrored normalized x/y/z; pixel x/y additionally saved; z is NOT meters',
            'metric_coordinates': 'camera-roll corrected pixels for geometry; centers normalized by source size',
            'sign_convention': 'pelvic: + anatomical RIGHT hip lower, - LEFT lower; trunk/swing: + toward configured facing',
            'warning': '2D proxies only, not anatomical pelvic anterior tilt; separate views are NOT synchronized or 3D',
            'timestamp': 'relative first logged frame milliseconds; host read-completion time or video presentation time',
            'missing_values': 'CSV NaN; per-metric validity; primary detection_valid alone does not validate other metrics',
            'statistics': 'raw valid frames, unweighted; no interpolation, no combined form score',
            'step_method': 'manual T boundaries; first/last intervals may be incomplete; not automatic gait detection',
            'video_saved': bool(configuration.get('save_video', False)),
            'video_timing': 'opt-in source.avi contains one unmirrored frame per metrics row, indexed by sample_index; fixed nominal playback FPS is not acquisition timing',
        }
        try:
            def writer(name, columns):
                stream = (self.path/name).open('x', newline='', encoding='utf-8')
                self.files.append(stream)
                output = csv.DictWriter(stream, fieldnames=columns)
                output.writeheader()
                return output
            metric_columns = COMMON + tuple(self.metrics) + tuple(f'{m}_smoothed' for m in self.metrics) + (
                'left_hip_visibility', 'right_hip_visibility', 'warning')
            self.metric_writer = writer('metrics.csv', metric_columns)
            self.landmark_writer = writer('landmarks.csv', COMMON + (
                'landmark_index', 'x', 'y', 'z', 'x_px', 'y_px', 'visibility', 'presence', 'landmark_valid'))
            self.step_writer = writer('steps.csv', ('step_index', 'start_s', 'end_s', 'manual_end', 'valid_count',
                                                   'pelvic_abs_mean_deg', 'pelvic_abs_max_deg', 'pelvic_abs_rom_deg'))
            self._write_metadata()
        except Exception:
            self._close_files()
            raise
        print(f'Recording: {self.path}')

    def _write_metadata(self):
        temporary = self.path/'metadata.json.tmp'
        with temporary.open('w', encoding='utf-8') as out:
            json.dump(self.metadata, out, indent=2, ensure_ascii=False, allow_nan=False)
        temporary.replace(self.path/'metadata.json')

    def event(self, name, value=None):
        if self.active:
            self.metadata['events'].append(dict(event=name, value=value, host_monotonic_ms=time.perf_counter_ns()/1e6,
                                                 last_frame_elapsed_s=self.elapsed_s))

    def mark_step(self):
        if self.active and self.mode == 'front':
            self.event('manual_step_boundary', self.step_index)
            self._write_step(True)

    def _write_step(self, manual):
        if self.mode != 'front' or self.step_rows == 0:
            return
        self.step_writer.writerow(dict(zip(self.step_writer.fieldnames, (
            self.step_index, self.step_start_s, self.elapsed_s, int(manual), self.step_stats.count,
            self.step_stats.mean if self.step_stats.count else 'NaN',
            self.step_stats.maximum if self.step_stats.count else 'NaN',
            self.step_stats.rom if self.step_stats.count else 'NaN'))))
        self.step_index += 1
        self.step_start_s = self.elapsed_s
        self.step_stats = RunningStats()
        self.step_rows = 0

    def log(self, timestamp_ms, measurement, width, height, camera_fps, image=None):
        if not self.active:
            return
        if measurement.mode != self.mode:
            raise ValueError('Cannot mix view modes within a session')
        if self.origin_ms is None:
            self.origin_ms = timestamp_ms
            self.metadata.update(first_frame_source_timestamp_ms=timestamp_ms, source_image_width=width, source_image_height=height)
            if self.metadata['configuration'].get('timestamp_domain') == 'host_monotonic_acquisition_ms':
                anchor = self.metadata['clock_anchor']
                wall_s = anchor['unix_time_ns']/1e9 + (timestamp_ms - anchor['host_monotonic_ms'])/1000
                self.metadata['video_recording_start_time'] = datetime.fromtimestamp(wall_s, timezone.utc).isoformat()
                self.metadata['video_start_event'] = 'first_logged_camera_frame_read_completion'
            self._write_metadata()
        elapsed_ms = timestamp_ms-self.origin_ms
        if elapsed_ms < self.elapsed_s*1000-1e-6:
            raise ValueError('Frame timestamps moved backwards')
        self.elapsed_s = elapsed_ms/1000
        common = {key: self.metadata[key] for key in ('participant_id', 'trial_group_id', 'session_id', 'view_mode')}
        common.update(timestamp=elapsed_ms, timestamp_ms=elapsed_ms, elapsed_time_s=self.elapsed_s,
                      treadmill_speed_kmh=self.metadata['configuration'].get('treadmill_speed_kmh'),
                      detection_valid=int(measurement.valid), fps=camera_fps, sample_index=self.rows, step_index=self.step_index)

        def number(value):
            return value if value is not None and math.isfinite(value) else 'NaN'

        common['treadmill_speed_kmh'] = number(common['treadmill_speed_kmh'])
        values = dict(common)
        values.update({key: number(measurement.raw.get(key)) for key in self.metrics})
        values.update({f'{key}_smoothed': number(measurement.smoothed.get(key)) for key in self.metrics})
        for name, index in (('left', 23), ('right', 24)):
            point = measurement.original_landmarks[index] if len(measurement.original_landmarks) > index else None
            values[f'{name}_hip_visibility'] = number(point.visibility if point else None)
        values['warning'] = '; '.join(measurement.warnings)
        self.metric_writer.writerow(values)
        for index in range(33):
            point = measurement.original_landmarks[index] if index < len(measurement.original_landmarks) else None
            coords = [getattr(point, key, None) for key in ('x', 'y', 'z', 'visibility', 'presence')]
            x, y, z, visibility, presence = coords
            self.landmark_writer.writerow(common | dict(
                landmark_index=index, x=number(x), y=number(y), z=number(z),
                x_px=number(x*width if x is not None else None), y_px=number(y*height if y is not None else None),
                visibility=number(visibility), presence=number(presence),
                landmark_valid=int(index < len(measurement.landmarks) and measurement.landmarks[index] is not None)))
        for key in self.metrics:
            self.stats.setdefault(key, RunningStats()).add(measurement.raw.get(key, float('nan')))
        signed = measurement.raw.get('pelvic_obliquity_signed_deg', float('nan'))
        if signed > 0:
            self.right_drop.add(signed)
        elif signed < 0:
            self.left_drop.add(-signed)
        self.step_stats.add(measurement.raw.get('pelvic_obliquity_abs_deg', float('nan')))
        self.step_rows += 1
        self.rows += 1
        self.valid_count += int(measurement.valid)
        if self.metadata['video_saved']:
            if image is None:
                raise ValueError('Video recording requires a source image')
            if self.video is None:
                fps = self.metadata['configuration'].get('nominal_source_fps', 30)
                fps = fps if fps is not None and math.isfinite(fps) and fps > 0 else 30
                self.video = cv2.VideoWriter(str(self.path/'source.avi'), cv2.VideoWriter_fourcc(*'MJPG'), fps, (width, height))
                if not self.video.isOpened():
                    raise OSError('Could not create optional source.avi recording')
                self.metadata['video_nominal_fps'] = fps
            if (width, height) != (self.metadata['source_image_width'], self.metadata['source_image_height']):
                raise ValueError('Video recording resolution changed')
            self.video.write(image)
        if self.rows % 30 == 0:
            for stream in self.files:
                stream.flush()

    def _close_files(self):
        try:
            if self.video is not None:
                self.video.release()
                self.video = None
        finally:
            streams, self.files = self.files, []
            error = None
            for stream in streams:
                try:
                    stream.close()
                except OSError as exc:
                    error = exc
            if error:
                raise error

    def stop(self):
        if not self.active:
            return None
        try:
            self._write_step(False)
        finally:
            self._close_files()
        self.metadata.update(session_ended_utc=datetime.now(timezone.utc).isoformat(), rows=self.rows,
                             valid_rows=self.valid_count, elapsed_time_s=self.elapsed_s,
                             summary={key: stat.summary() for key, stat in self.stats.items()})
        if self.mode == 'front':
            self.metadata['directional_asymmetry'] = {
                'right_lower_frames': self.right_drop.summary(), 'left_lower_frames': self.left_drop.summary(),
                'definition': 'conditional absolute means by signed pelvic angle; not gait-phase or clinical asymmetry',
            }
        self._write_metadata()
        print(f'Saved: {self.path} ({self.rows} frames)')
        return self.path
