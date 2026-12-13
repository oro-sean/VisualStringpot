import datetime as dt

import numpy as np
import pytest

from vsp import calibrate
from vsp.calibrate import KnownPoint
from vsp.frames import Frame


def frames(n=60, step=1.0, clock=True, start=dt.datetime(2022, 4, 6, 16, 19, 31)):
    return [Frame(i, "G%04d.JPG" % (i + 1), i * step, start + dt.timedelta(seconds=i * step) if clock else None)
            for i in range(n)]


def pts(pairs):
    return [KnownPoint(mm, 0, 1, native, 5, 0.01) for mm, native in pairs]


def test_no_points_means_start_is_zero():
    native = np.r_[np.full(15, 7.0), np.full(15, 9.0)]
    cal = calibrate.solve([], native)
    assert cal.source == "none" and cal.passed is None
    assert np.allclose(cal.apply(native)[:15], 0.0) and np.allclose(cal.apply(native)[15:], 2.0)


def test_one_point_fixes_the_zero_only():
    cal = calibrate.solve(pts([(12.0, 3.5)]), np.zeros(5))
    assert cal.gain == 1.0 and cal.offset == pytest.approx(8.5)
    assert cal.passed is None and cal.fitted_gain is None


def test_several_points_keep_own_scale_by_default():
    native = np.array([0.0, 10.0, 20.0, 30.0])
    known = 5.0 + 1.01 * native                              # the truth says the tool reads 1 % short
    cal = calibrate.solve(pts(zip(known, native)), native, tolerance=1.0)
    assert cal.gain == 1.0 and not cal.used_fitted_scale
    assert cal.fitted_gain == pytest.approx(1.01)
    assert max(abs(e) for e in cal.errors_own_scale) == pytest.approx(0.15, abs=1e-6)
    assert max(abs(e) for e in cal.errors_fitted_scale) < 1e-9
    assert cal.passed is True


def test_fit_gain_applies_the_fitted_scale():
    native = np.array([0.0, 10.0, 20.0, 30.0])
    known = 5.0 + 1.05 * native
    cal = calibrate.solve(pts(zip(known, native)), native, fit_gain=True)
    assert cal.used_fitted_scale and cal.gain == pytest.approx(1.05) and cal.offset == pytest.approx(5.0)
    assert np.allclose(cal.apply(native), known)


def test_fail_when_a_point_is_outside_the_tolerance():
    native = np.array([0.0, 10.0, 20.0, 30.0])
    known = np.array([0.0, 10.0, 22.0, 30.0])
    cal = calibrate.solve(pts(zip(known, native)), native, tolerance=1.0)
    assert cal.passed is False and cal.worst_error > 1.0


def test_reversed_direction_is_followed():
    native = np.array([0.0, 10.0, 20.0])
    known = np.array([40.0, 30.0, 20.0])
    cal = calibrate.solve(pts(zip(known, native)), native)
    assert cal.reversed and cal.gain == -1.0
    assert np.allclose(cal.apply(native), known)
    assert cal.fitted_gain == pytest.approx(1.0)


def test_carried_gain_is_used():
    cal = calibrate.solve(pts([(10.0, 5.0)]), np.zeros(3), base_gain=1.02)
    assert cal.gain == 1.02 and cal.apply(5.0) == pytest.approx(10.0)


def test_points_from_holds_pairs_in_order_and_skips_nan():
    from vsp.series import Hold
    holds = [Hold(0, 9, 0, 9, 10, 1.0, 0.01), Hold(20, 29, 20, 29, 10, 5.0, 0.01), Hold(40, 49, 40, 49, 10, 9.0, 0.01)]
    p = calibrate.points_from_holds(holds, [0.0, float("nan"), 8.0])
    assert [(q.mm, q.native) for q in p] == [(0.0, 1.0), (8.0, 9.0)]
    assert calibrate.points_from_holds(holds, [0.0, 4.0]) is None


@pytest.mark.parametrize("value,which,expected", [
    ("G0005.JPG", "start", 4), ("g0005", "end", 4), ("16:19:40", "start", 9), ("16:19:40", "end", 9),
    ("16:19:40.5", "start", 10), ("16:19:40.5", "end", 9), (12.0, "start", 12), (12.4, "end", 12),
    ("2022-04-06 16:20:00", "start", 29), (dt.time(16, 19, 33), "start", 2),
    (dt.datetime(2022, 4, 6, 16, 19, 35), "end", 4),
])
def test_resolve_moment(value, which, expected):
    assert calibrate.resolve_moment(value, frames(), which) == expected


def test_resolve_moment_errors():
    with pytest.raises(calibrate.CalibrationError):
        calibrate.resolve_moment("not a time", frames(), "start")
    with pytest.raises(calibrate.CalibrationError):
        calibrate.resolve_moment("16:19:40", frames(clock=False), "start")
    with pytest.raises(calibrate.CalibrationError):
        calibrate.resolve_moment(500.0, frames(), "start")


def test_points_from_config_takes_the_median_of_the_frames():
    from vsp.config import PointCfg
    native = np.arange(60, dtype=float)
    native[12] = np.nan
    p = calibrate.points_from_config(native, frames(), [PointCfg(3.0, "16:19:41", "16:19:45")])
    assert (p[0].first, p[0].last) == (10, 14) and p[0].native == pytest.approx(12.0) and p[0].n == 4
    with pytest.raises(calibrate.CalibrationError):
        calibrate.points_from_config(np.full(60, np.nan), frames(), [PointCfg(3.0, 0, 5)])
