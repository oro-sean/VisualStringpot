"""Cleaning the position series, and finding the stretches where the mast was held still."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def noise_sigma(x) -> float:
    """Frame-to-frame noise of a series, from the differences between neighbouring readings."""
    v = np.asarray(x, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size < 3:
        return 0.0
    d = np.diff(v)
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2.0))


def despike(t, x, spike_mm: float = 0.3, reach: int = 3, n_sigmas: float = 3.0):
    """Replace single readings that jump away from both their neighbours and come straight back.

    A reading is a spike when it differs from the reading before it and the reading after it, in the
    same direction, by more than spike_mm on top of the noise, while those two neighbours agree with
    each other.  The allowance grows with how fast the series is moving just before and after, so the
    first frame of a quick move, the last frame of a hold and the turning point of an out-and-back
    move are left alone.  A spike is replaced by the straight line between its neighbours.

    Neighbours are the nearest readings within reach frames; a reading without one on each side is
    not judged.  Two or more bad readings in a row are not touched: nothing in the series itself says
    which of them to believe.  Returns (cleaned, replaced).
    """
    t = np.asarray(t, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    out = x.copy()
    replaced = np.zeros(len(x), bool)
    idx = np.nonzero(np.isfinite(x))[0]
    if idx.size < 3:
        return out, replaced
    v = x[idx]
    limit = n_sigmas * noise_sigma(v) + float(spike_mm)
    near = np.diff(idx) <= reach                       # near[j]: readings j and j + 1 are close enough in frames
    step = np.abs(np.diff(v))                          # step[j]: change from reading j to j + 1
    m = idx.size
    j = np.arange(1, m - 1)
    before, after = v[j] - v[j - 1], v[j] - v[j + 1]
    # how fast the series moves on either side of the three readings, where that can be seen
    speed = np.zeros(j.size)
    has = j >= 2
    speed[has] = np.where(near[j[has] - 2], step[j[has] - 2], 0.0)
    has = j + 2 < m
    speed[has] = np.maximum(speed[has], np.where(near[j[has] + 1], step[j[has] + 1], 0.0))
    allow = limit + speed
    spike = (near[j - 1] & near[j] & (np.sign(before) == np.sign(after))
             & (np.minimum(np.abs(before), np.abs(after)) > allow) & (np.abs(v[j + 1] - v[j - 1]) <= allow))
    for q in j[spike]:
        a, b = idx[q - 1], idx[q + 1]
        out[idx[q]] = np.interp(t[idx[q]], [t[a], t[b]], [x[a], x[b]]) if t[b] > t[a] else 0.5 * (x[a] + x[b])
        replaced[idx[q]] = True
    return out, replaced


def fill_gaps(t, x, max_gap: int, max_step: float = float("inf")):
    """Join the readings across runs of up to max_gap missing frames, by straight lines in time.

    A gap is only filled when the readings on its two sides differ by no more than max_step:
    across a bigger step nobody knows when the move happened, and a straight line would be a guess.
    Longer runs, and missing frames at either end, are left empty.  Returns (filled, was_filled).
    """
    x = np.asarray(x, dtype=np.float64).copy()
    t = np.asarray(t, dtype=np.float64)
    filled = np.zeros(len(x), bool)
    if max_gap <= 0:
        return x, filled
    ok = np.isfinite(x)
    i, n = 0, len(x)
    while i < n:
        if ok[i]:
            i += 1
            continue
        j = i
        while j < n and not ok[j]:
            j += 1
        if i > 0 and j < n and (j - i) <= max_gap and abs(x[j] - x[i - 1]) <= max_step:
            x[i:j] = np.interp(t[i:j], [t[i - 1], t[j]], [x[i - 1], x[j]])
            filled[i:j] = True
        i = j
    return x, filled


@dataclass
class Hold:
    first: int            # frame index where the hold starts
    last: int             # frame index where it ends (inclusive)
    t0: float
    t1: float
    n: int                # frames with a reading
    value: float          # median position over the hold
    spread: float         # robust standard deviation over the hold

    @property
    def seconds(self) -> float:
        return self.t1 - self.t0


def _flat_pieces(t, x, a, b, min_hold_s, band, dt, out):
    """Split x[a..b] (already within a 2 x band range) into pieces that are level, and keep the long ones.

    Level means two things: the first and last thirds agree to within half the band, and the
    creep between them is slower than a third of the band per minimum hold time.  The second
    test is what stops a slow, steady move from being reported as a row of short holds.
    """
    if t[b] - t[a] + dt < min_hold_s or b - a + 1 < 3:
        return
    seg = x[a:b + 1]
    third = max(len(seg) // 3, 1)
    step = float(np.median(seg[-third:]) - np.median(seg[:third]))
    apart = float(np.mean(t[b - third + 1:b + 1]) - np.mean(t[a:a + third]))
    rate = abs(step) / apart if apart > 0 else 0.0
    if abs(step) <= 0.5 * band and rate <= band / (3.0 * min_hold_s):
        med = float(np.median(seg))
        while a < b and abs(x[a] - med) > 0.5 * band:          # shave off the end of a move
            a += 1
        while b > a and abs(x[b] - med) > 0.5 * band:
            b -= 1
        if t[b] - t[a] + dt >= min_hold_s and b - a + 1 >= 3:
            out.append((a, b))
        return
    # the level changes inside this stretch: cut it where the change is strongest and look at both parts
    c = np.cumsum(seg - seg.mean())
    k = int(np.argmax(np.abs(c[:-1])))
    _flat_pieces(t, x, a, a + k, min_hold_s, band, dt, out)
    _flat_pieces(t, x, a + k + 1, b, min_hold_s, band, dt, out)


def _creeping(t, x, a, b, band, rate_max):
    """True when x[a..b], widened to the neighbouring frames that lie within the band of its level, has a trend."""
    med = float(np.median(x[a:b + 1]))
    n, size = len(x), b - a + 1
    lo, hi = a, b
    while lo > 0 and a - lo < size and np.isfinite(x[lo - 1]) and abs(x[lo - 1] - med) <= band:
        lo -= 1
    while hi + 1 < n and hi - b < size and np.isfinite(x[hi + 1]) and abs(x[hi + 1] - med) <= band:
        hi += 1
    if hi - lo + 1 < 4 or t[hi] <= t[lo]:
        return False
    slope = np.polyfit(t[lo:hi + 1] - t[lo], x[lo:hi + 1], 1)[0]
    return abs(slope) > rate_max


def find_holds(t, x, min_hold_s: float = 5.0, band: float = 0.3):
    """Stretches where the position stays within +-band of a level for at least min_hold_s.

    A stretch that creeps steadily (a slow ramp) is not a hold, and a small step inside a
    stretch splits it in two.  Returns a list of Hold, in time order.
    """
    t = np.asarray(t, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    ok = np.isfinite(x)
    if ok.sum() < 3:
        return []
    dt = float(np.median(np.diff(t))) if n > 1 else 1.0
    dt = dt if dt > 0 else 1.0
    holds = []
    i = 0
    while i < n:
        if not ok[i]:
            i += 1
            continue
        j, lo, hi = i, x[i], x[i]
        while j + 1 < n and ok[j + 1] and max(hi, x[j + 1]) - min(lo, x[j + 1]) <= 2 * band:
            j += 1
            lo, hi = min(lo, x[j]), max(hi, x[j])
        _flat_pieces(t, x, i, j, min_hold_s, band, dt, holds)
        i = j + 1
    # a short piece of a slow, steady move can look level by chance; its surroundings give it away
    holds = [(a, b) for a, b in holds if not _creeping(t, x, a, b, band, band / (3.0 * min_hold_s))]
    # join pieces of the same hold that a short break split apart
    merged = []
    for a, b in holds:
        if merged:
            pa, pb = merged[-1]
            if abs(np.median(x[pa:pb + 1]) - np.median(x[a:b + 1])) <= 0.5 * band and t[a] - t[pb] <= min_hold_s:
                between = x[pb + 1:a]
                between = between[np.isfinite(between)]
                if between.size == 0 or np.all(np.abs(between - np.median(x[pa:pb + 1])) <= band):
                    merged[-1] = (pa, b)
                    continue
        merged.append((a, b))
    out = []
    for a, b in merged:
        seg = x[a:b + 1]
        seg = seg[np.isfinite(seg)]
        med = float(np.median(seg))
        out.append(Hold(int(a), int(b), float(t[a]), float(t[b]), int(seg.size), med,
                        float(1.4826 * np.median(np.abs(seg - med)))))
    return out
