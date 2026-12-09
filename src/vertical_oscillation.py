"""Gap-aware filtering, height scale and gravitational potential energy ranges."""
from dataclasses import dataclass
import math
from statistics import median

import numpy as np
from scipy.signal import savgol_filter

G = 9.81


@dataclass(frozen=True)
class Calibration:
    p1_px: tuple[float, float]
    p2_px: tuple[float, float]
    known_length_m: float
    width: int
    height: int
    frame_id: int = 0

    def __post_init__(self):
        if (self.width < 2 or self.height < 2 or self.frame_id < 0 or not math.isfinite(self.known_length_m)
                or self.known_length_m <= 0 or any(not (0 <= x < self.width and 0 <= y < self.height)
                                                  for x, y in (self.p1_px, self.p2_px))
                or self.pixel_length < 2 or not math.isfinite(self.scale)):
            raise ValueError('校正には画像内の異なる2点（2 px以上）と正の既知長（m）が必要です。')

    @property
    def pixel_length(self) -> float:
        return math.dist(self.p1_px, self.p2_px)

    @property
    def scale(self) -> float:
        return self.known_length_m / self.pixel_length


def potential_energy(delta_m: float | None, mass_kg: float | None = None) -> tuple[float | None, float | None]:
    if mass_kg is not None and (not math.isfinite(mass_kg) or mass_kg <= 0):
        raise ValueError('質量は正の値（kg）で指定してください。')
    if delta_m is None:
        return None, None
    if not math.isfinite(delta_m) or delta_m < 0:
        raise ValueError('高さの変化幅は有限の非負値です。')
    specific = G * delta_m
    return specific, specific * mass_kg if mass_kg is not None else None


@dataclass(frozen=True)
class FilterSettings:
    kind: str = 'none'
    window_frames: int = 5

    def __post_init__(self):
        if self.kind not in ('none', 'savgol') or not 3 <= self.window_frames <= 31 or self.window_frames % 2 != 1:
            raise ValueError('フィルタの窓幅は3〜31の奇数フレームです。')

    def metadata(self) -> dict:
        return dict(kind=self.kind, window_frames=self.window_frames if self.kind != 'none' else None,
                    polynomial_order=2 if self.kind == 'savgol' else None, cutoff_hz=None,
                    targets=['estimated_com_height', 'hip_midpoint_height'],
                    missing_policy='no interpolation across gaps; short runs remain raw',
                    sampling_policy='VFR runs with >5% irregularity remain raw')


def max_frame_gap(times: list[float]) -> float:
    return 1.75 * median(b - a for a, b in zip(times, times[1:])) if len(times) > 1 else 0.


def valid_runs(values, times):
    """Yield half-open contiguous spans; split missing samples and time jumps."""
    limit = max_frame_gap(times)
    start = None
    for i, value in enumerate(values):
        if start is not None and (value is None or times[i] - times[i - 1] > limit):
            yield start, i
            start = None
        if start is None and value is not None:
            start = i
    if start is not None:
        yield start, len(values)


def filter_heights(values, times, settings: FilterSettings):
    output = list(values)
    if settings.kind == 'savgol':
        for a, b in valid_runs(values, times):
            if b - a >= settings.window_frames:
                steps = np.diff(times[a:b])
                if np.max(np.abs(steps / np.median(steps) - 1)) <= .05:
                    output[a:b] = savgol_filter(values[a:b], settings.window_frames, 2).tolist()
    return output


def height_range(values):
    if not values or any(value is None or not math.isfinite(value) for value in values):
        return None, None, None
    top, bottom = max(values), min(values)
    return top, bottom, top - bottom
