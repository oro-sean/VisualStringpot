"""Known positions: tying the measured travel to real millimetres, and the dock-test verdict.

The tool's own scale comes from the moving target's size, so it reads true
millimetres of travel without help.  What it cannot know is where zero is.  One
known position fixes the zero.  Two or more also check the scale: the report
shows the error at every known position with the tool's own scale and with a
scale fitted to the known positions, and says which of the two was applied.
"""
from __future__ import annotations

import datetime as _dt
import math
import os
import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


class CalibrationError(ValueError):
    """A known position could not be matched to frames."""


@dataclass
class KnownPoint:
    mm: float                 # the position the user says it was
    first: int
    last: int
    native: float             # what the tool measured there, on its own scale and zero
    n: int                    # frames with a reading
    spread: float
    label: str = ""


@dataclass
class Calibration:
    gain: float = 1.0                     # applied: position = gain * native + offset
    offset: float = 0.0
    source: str = "none"                  # none, one known position, known positions
    reversed: bool = False                # the known positions run against the tool's default direction
    points: list = field(default_factory=list)
    errors_own_scale: list = field(default_factory=list)      # error at each point with the tool's own scale
    errors_fitted_scale: list = field(default_factory=list)   # and with the scale fitted to the points
    fitted_gain: Optional[float] = None   # scale correction the known positions ask for (1 = none)
    fitted_gain_se: Optional[float] = None
    fitted_offset: Optional[float] = None
    used_fitted_scale: bool = False
    tolerance: float = 1.0
    passed: Optional[bool] = None         # dock-test verdict on the applied calibration; None = not enough points
    worst_error: Optional[float] = None
    notes: list = field(default_factory=list)
    applied: bool = True                  # False when known positions were given but could not be used

    def apply(self, native):
        return self.gain * np.asarray(native, dtype=np.float64) + self.offset


_TIME = re.compile(r"^(\d{1,2}):(\d{2})(?::(\d{2}(?:\.\d+)?))?$")


def resolve_moment(value, frames, which: str) -> int:
    """Turn a start or end written in the config into a frame index.

    value may be a frame's file name, a clock time (16:20:05), a date and time, or seconds from the
    first frame.  which is "start" (first frame at or after the moment) or "end" (last frame at or before).
    """
    times = np.array([f.t for f in frames])
    clocks = [f.clock for f in frames]
    target = None
    if isinstance(value, str):
        v = value.strip()
        names = {f.name.lower(): f.index for f in frames}
        stems = {os.path.splitext(f.name)[0].lower(): f.index for f in frames}
        if v.lower() in names:
            return names[v.lower()]
        if v.lower() in stems:
            return stems[v.lower()]
        m = _TIME.match(v)
        if m:
            value = _dt.time(int(m.group(1)), int(m.group(2)), int(float(m.group(3) or 0)),
                             int(round((float(m.group(3) or 0) % 1) * 1e6)))
        else:
            try:
                value = _dt.datetime.fromisoformat(v.replace("T", " "))
            except ValueError:
                raise CalibrationError("%r is not a frame name, a time like 16:20:05, or a date and time" % v) from None
    if isinstance(value, _dt.time) and not isinstance(value, _dt.datetime):
        if clocks[0] is None:
            raise CalibrationError("the frames have no clock times, so %s cannot be used; give seconds from the "
                                   "first frame or a file name instead" % value)
        day = clocks[0].date()
        value = _dt.datetime.combine(day, value)
        if value < clocks[0] - _dt.timedelta(hours=12):          # session runs past midnight
            value += _dt.timedelta(days=1)
    if isinstance(value, _dt.datetime):
        if clocks[0] is None:
            raise CalibrationError("the frames have no clock times, so %s cannot be used" % value)
        target = (value.replace(tzinfo=None) - clocks[0]).total_seconds() + times[0]
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        target = float(value)
    if target is None:
        raise CalibrationError("cannot read %r as a moment in the session" % (value,))
    eps = 1e-6
    if which == "start":
        idx = np.nonzero(times >= target - eps)[0]
        if idx.size == 0:
            raise CalibrationError("a known position starts after the last frame (%r)" % (value,))
        return int(idx[0])
    idx = np.nonzero(times <= target + eps)[0]
    if idx.size == 0:
        raise CalibrationError("a known position ends before the first frame (%r)" % (value,))
    return int(idx[-1])


def _point(native, first, last, mm, label):
    seg = np.asarray(native[first:last + 1], dtype=np.float64)
    seg = seg[np.isfinite(seg)]
    if seg.size == 0:
        raise CalibrationError("there is no reading in the frames of the known position %s" % label)
    med = float(np.median(seg))
    return KnownPoint(float(mm), int(first), int(last), med, int(seg.size),
                      float(1.4826 * np.median(np.abs(seg - med))), label)


def points_from_config(native, frames, point_cfgs):
    pts = []
    for k, p in enumerate(point_cfgs):
        first = resolve_moment(p.start, frames, "start")
        last = resolve_moment(p.end, frames, "end")
        if last < first:
            raise CalibrationError("known position %d ends before it starts" % (k + 1))
        pts.append(_point(native, first, last, p.mm, "%d (%g mm)" % (k + 1, p.mm)))
    return pts


def points_from_holds(holds, holds_mm):
    """Pair the holds the tool found with the positions the user listed, in order.  nan skips a hold."""
    if len(holds) != len(holds_mm):
        return None
    pts = []
    for k, (h, mm) in enumerate(zip(holds, holds_mm)):
        if mm is None or (isinstance(mm, float) and math.isnan(mm)):
            continue
        pts.append(KnownPoint(float(mm), h.first, h.last, h.value, h.n, h.spread, "hold %d" % (k + 1)))
    return pts


def solve(points, native, base_gain: Optional[float] = None, fit_gain: bool = False, tolerance: float = 1.0) -> Calibration:
    """Work out gain and offset from the known points (or a start-at-zero offset when there are none)."""
    cal = Calibration(tolerance=float(tolerance))
    g0 = 1.0 if base_gain is None else float(base_gain)
    native = np.asarray(native, dtype=np.float64)
    if not points:
        ok = native[np.isfinite(native)]
        start = float(np.median(ok[:10])) if ok.size else 0.0
        cal.gain, cal.offset, cal.source = g0, -g0 * start, "none"
        cal.notes.append("No known position was given, so positions are relative to the start of the session "
                         "(the median of the first 10 readings is zero).")
        return cal
    x = np.array([p.native for p in points])
    y = np.array([p.mm for p in points])
    cal.points = list(points)
    distinct = len(points) >= 2 and (y.max() - y.min()) >= 1.0 and (x.max() - x.min()) > 1e-6
    if distinct:
        b, a = np.polyfit(x, y, 1)
        if b < 0:                                    # the user's positive direction is the other way
            cal.reversed = True
            g0 = -g0
        fitted_native_gain = float(b)
        cal.fitted_gain = float(b / g0)
        cal.fitted_offset = float(a)
        cal.errors_fitted_scale = list((a + b * x) - y)
        if len(points) >= 3:
            res = (a + b * x) - y
            sxx = float(np.sum((x - x.mean()) ** 2))
            cal.fitted_gain_se = float(np.sqrt(np.sum(res ** 2) / (len(points) - 2) / sxx) / abs(g0))
    offset = float(np.mean(y - g0 * x))
    cal.errors_own_scale = list((g0 * x + offset) - y)
    if fit_gain and distinct:
        cal.gain, cal.offset, cal.used_fitted_scale = fitted_native_gain, cal.fitted_offset, True
        applied_errors = cal.errors_fitted_scale
    else:
        cal.gain, cal.offset = g0, offset
        applied_errors = cal.errors_own_scale
        if fit_gain and not distinct:
            cal.notes.append("fit_gain needs at least two known positions that differ by 1 mm or more; "
                             "the tool's own scale was kept.")
    cal.source = "one known position" if len(points) == 1 else "%d known positions" % len(points)
    cal.worst_error = float(np.max(np.abs(applied_errors)))
    if distinct:
        cal.passed = bool(cal.worst_error <= tolerance)
    return cal
