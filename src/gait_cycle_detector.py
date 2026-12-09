"""Estimated same-side stride boundaries; not validated foot contact events."""
from dataclasses import dataclass
import math

from scipy.signal import find_peaks

from .vertical_oscillation import valid_runs

METHOD = 'positive peaks of near-side ankle forward displacement relative to ipsilateral hip, with manual frame-ID review/override'
MIN_CYCLE_S, MAX_CYCLE_S = .35, 1.6
PROMINENCE_OF_IMAGE_HEIGHT = .012


@dataclass(frozen=True)
class Cycle:
    start: int  # index within the selected frame array, not source frame ID
    end: int
    duration_s: float
    timing_valid: bool


def candidate_frames(signal, times, frame_ids):
    """Find local maxima within valid continuous spans with a time-domain refractory period."""
    found = []
    for a, b in valid_runs(signal, times):
        peaks, properties = find_peaks(signal[a:b], prominence=PROMINENCE_OF_IMAGE_HEIGHT)
        chosen = []
        for peak, _ in sorted(zip(peaks, properties['prominences']), key=lambda item: -item[1]):
            idx = a + int(peak)
            if all(abs(times[idx] - times[j]) >= MIN_CYCLE_S for j in chosen):
                chosen.append(idx)
        found.extend(chosen)
    return tuple(frame_ids[i] for i in sorted(found))


def parse_boundaries(text: str) -> tuple[int, ...]:
    try:
        return tuple(int(token) for token in text.replace(',', ' ').split())
    except ValueError as error:
        raise ValueError('周期境界を整数のフレームIDで指定してください（空白またはカンマ区切り）。') from error


def cycles_from_boundaries(boundaries, times, frame_ids):
    if any(a >= b for a, b in zip(boundaries, boundaries[1:])):
        raise ValueError('周期境界は重複なしの昇順で指定してください。')
    lookup = {value: i for i, value in enumerate(frame_ids)}
    if any(value not in lookup for value in boundaries):
        raise ValueError('周期境界には現在の解析区間に含まれるフレームIDを指定してください。')
    output = []
    for start, end in zip(boundaries, boundaries[1:]):
        a, b = lookup[start], lookup[end]
        duration = times[b] - times[a]
        # Require a physical duration and at least three interior samples.
        ok = math.isfinite(duration) and MIN_CYCLE_S <= duration <= MAX_CYCLE_S and b - a >= 4
        output.append(Cycle(a, b, duration, ok))
    return output
