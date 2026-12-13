"""The arithmetic that turns detections into millimetres, tested on made-up detections with a known answer."""
import numpy as np
import pytest

from vsp import measure


# ---------------------------------------------------------------------------- helpers
def test_robust_line_ignores_outliers():
    x = np.linspace(0, 10, 50)
    y = 2.0 + 0.5 * x
    y[[3, 17, 40]] += 5.0
    a, b, kept = measure.robust_line(x, y, tol=0.1)
    assert a == pytest.approx(2.0) and b == pytest.approx(0.5) and kept.sum() == 47
    assert measure.robust_line([1.0, 1.0, 1.0], [1.0, 2.0, 3.0], 0.1) is None


def test_integrate_scale_matches_a_numerical_integral():
    ka, kb = 8.0, 0.004
    for d in (-150.0, 40.0, 300.0):
        x = np.linspace(0.0, d, 20001)
        f = 1.0 / (ka + kb * x)
        numeric = float(np.sum(f[:-1] + f[1:]) * (x[1] - x[0]) / 2.0)
        assert measure.integrate_scale(d, ka, kb) == pytest.approx(numeric, abs=1e-7)
    assert measure.integrate_scale(40.0, ka, 0.0) == pytest.approx(5.0)


def test_mad_sigma_is_a_standard_deviation_that_outliers_cannot_move():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 2.0, 5000)
    x[:50] = 1000.0
    assert measure.mad_sigma(x) == pytest.approx(2.0, rel=0.06)
    assert np.isnan(measure.mad_sigma([np.nan, np.nan]))


# ---------------------------------------------------------------------------- markers
def marker_track(s, ka=8.0, kb=0.004, angle_deg=4.0, size_mm=22.0, noise=0.0, seed=0):
    """Corners of a fixed and a moving marker, for a moving marker that travels s millimetres along a line.

    The picture's scale grows along the line (ka + kb d pixels per millimetre at d pixels), as it does
    when a wide lens looks along the travel, and the camera shakes a little from frame to frame.
    """
    rng = np.random.default_rng(seed)
    s = np.asarray(s, dtype=np.float64)
    n = len(s)
    a = np.radians(angle_deg)
    along, across = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    d = ka * np.expm1(kb * s) / kb
    half = (0.5 * size_mm * (ka + kb * d))[:, None]
    centre = np.array([500.0, 300.0]) + d[:, None] * along
    moving = np.stack([centre - half * along - half * across, centre + half * along - half * across,
                       centre + half * along + half * across, centre - half * along + half * across], axis=1)
    h = 0.5 * size_mm * 9.0
    fixed = np.tile(np.array([[900.0 - h, 600.0 - h], [900.0 + h, 600.0 - h], [900.0 + h, 600.0 + h], [900.0 - h, 600.0 + h]]),
                    (n, 1, 1))
    shake = rng.normal(0, 2.0, (n, 1, 2))
    return fixed + shake + rng.normal(0, noise, fixed.shape), moving + shake + rng.normal(0, noise, moving.shape)


def test_marker_series_follows_a_scale_that_changes_along_the_travel():
    s = np.r_[np.linspace(0, 40, 200), np.linspace(40, 0, 200)]
    fixed, moving = marker_track(s, noise=0.02)
    ser = measure.marker_series(fixed, moving, 22.0)
    assert ser.info["axis_source"] == "session" and abs(ser.info["axis_deg"] - 4.0) < 0.05
    assert ser.info["scale_model"] == "linear"
    assert ser.ok.all()
    assert np.ptp(ser.native - s) < 0.02
    # one scale for the whole travel, the usual shortcut, would be out by most of a millimetre here
    one_scale = ser.columns["marker_d_px"] / ser.info["scale_px_per_mm"]
    assert np.ptp(one_scale - s) > 0.5


def test_positive_is_to_the_right_in_the_picture():
    s = np.linspace(0, 40, 100)
    fixed, moving = marker_track(s, angle_deg=184.0)              # the part moves to the left as s grows
    ser = measure.marker_series(fixed, moving, 22.0)
    assert np.allclose(ser.native - ser.native[0], -(s - s[0]), atol=0.02)
    assert abs(ser.info["axis_deg"] - 4.0) < 0.05


def test_marker_series_drops_frames_that_fail_the_size_and_position_checks():
    s = np.linspace(0, 40, 300)
    fixed, moving = marker_track(s, noise=0.02)
    c = moving[50].mean(0)
    moving[50] = c + 1.05 * (moving[50] - c)                      # read 5 % too big
    moving[120] += 6.0 * np.array([-np.sin(np.radians(4.0)), np.cos(np.radians(4.0))])    # 6 pixels off the line of travel
    c = fixed[200].mean(0)
    fixed[200] = c + 0.95 * (fixed[200] - c)                      # the fixed marker read too small
    moving[250] = np.nan                                          # not found
    ser = measure.marker_series(fixed, moving, 22.0)
    assert ser.flags["marker_size"].nonzero()[0].tolist() == [50, 200]
    assert ser.flags["marker_off_axis"].nonzero()[0].tolist() == [120]
    assert ser.flags["no_moving_marker"].nonzero()[0].tolist() == [250]
    assert np.isnan(ser.native[[50, 120, 200, 250]]).all() and ser.ok.sum() == 296
    assert np.ptp((ser.native - s)[ser.ok]) < 0.02


def test_marker_series_with_almost_no_travel_takes_the_direction_from_the_marker():
    rng = np.random.default_rng(2)
    s = 20.0 + rng.normal(0, 0.02, 80)
    fixed, moving = marker_track(s, noise=0.05)
    ser = measure.marker_series(fixed, moving, 22.0)
    assert ser.info["axis_source"] == "marker" and ser.info["scale_model"] == "constant"
    assert any("too little to find the direction of travel" in w for w in ser.warnings)
    assert abs(ser.info["axis_deg"] - 4.0) < 0.5
    assert np.ptp(ser.native - s) < 0.05
    told = measure.marker_series(fixed, moving, 22.0, axis_deg=4.0)
    assert told.info["axis_source"] == "config" and not told.warnings


def test_marker_series_warns_when_the_markers_are_small_in_the_picture():
    s = np.linspace(0, 40, 100)
    fixed, moving = marker_track(s, ka=2.3, kb=0.001, noise=0.02)         # about 50 pixels across
    ser = measure.marker_series(fixed, moving, 22.0)
    assert ser.ok.all() and any("markers are small in the picture" in w and "about 5" in w for w in ser.warnings)
    fixed, moving = marker_track(s, ka=3.5, kb=0.001, noise=0.02)         # about 80 pixels across
    assert not measure.marker_series(fixed, moving, 22.0).warnings


def test_marker_series_needs_both_markers_together_in_three_frames():
    fixed, moving = marker_track(np.linspace(0, 10, 20))
    moving[2:] = np.nan
    ser = measure.marker_series(fixed, moving, 22.0)
    assert not ser.ok.any() and "only 2 frames" in ser.warnings[0]


# ---------------------------------------------------------------------------- tape
C1, C2, X0, HALF = 36.0, 2.0, 600.0, 300.0


def px_of(mm):
    """Pixel position of a point mm millimetres along the travel, for a scale that changes along it:
    the inverse of mm = C1 u + C2 u^2 with u = (x - X0) / HALF, about 7.5 to 9.4 pixels per millimetre."""
    return X0 + HALF * (-C1 + np.sqrt(C1 ** 2 + 4.0 * C2 * np.asarray(mm, dtype=np.float64))) / (2.0 * C2)


def tape_arrays(s, noise=0.0, seed=0):
    """Edges of a fixed stripe and a 34 mm patch whose centre is at s millimetres, as the detector reports them."""
    rng = np.random.default_rng(seed)
    n = len(s)
    one = np.ones(n)
    shake = rng.normal(0, 1.5, n)
    stripe = dict(L=1100.0 + shake, R=1920.0 + shake, T=760.0 * one, B=900.0 * one, sL=0.4 * one, sR=0.4 * one)
    patch = dict(L=px_of(s - 17.0) + shake + rng.normal(0, noise, n), R=px_of(s + 17.0) + shake + rng.normal(0, noise, n),
                 T=300.0 * one, B=470.0 * one, sL=0.4 * one, sR=0.4 * one)
    return stripe, patch


OUT_AND_BACK = np.r_[np.linspace(-15, 20, 150), np.linspace(20, -15, 150)]


def test_fit_ruler_recovers_a_scale_that_changes_along_the_travel():
    s = OUT_AND_BACK
    xl, xr = px_of(s - 17.0), px_of(s + 17.0)
    ruler = measure.fit_ruler(xl, xr, 34.0, tol_px=1.0)
    assert ruler is not None and ruler.degree >= 2
    assert np.abs(ruler(xr) - ruler(xl) - 34.0).max() < 1e-3
    assert np.ptp(0.5 * (ruler(xl) + ruler(xr)) - s) < 2e-3
    assert ruler.px_per_mm(px_of(0.0)) == pytest.approx(HALF / C1, rel=1e-3)
    # the usual shortcut, the middle of the two edges times one scale, is out by tenths of a millimetre here
    mid = 0.5 * (xl + xr)
    shortcut = (mid - mid[0]) * 34.0 / np.median(xr - xl)
    assert np.ptp(shortcut - (s - s[0])) > 0.2


def test_fit_ruler_with_little_travel_keeps_to_one_scale():
    s = np.linspace(0.0, 2.0, 60)
    ruler = measure.fit_ruler(px_of(s - 17.0), px_of(s + 17.0), 34.0, tol_px=1.0)
    assert ruler.degree == 1
    assert measure.fit_ruler(px_of(s[:4] - 17.0), px_of(s[:4] + 17.0), 34.0, tol_px=1.0) is None


def test_tape_series_measures_travel_and_reports_its_scale():
    stripe, patch = tape_arrays(OUT_AND_BACK, noise=0.03)
    ser = measure.tape_series(stripe, patch, 34.0, stripe_length_mm=87.0)
    assert ser.ok.all() and np.ptp(ser.native - OUT_AND_BACK) < 0.03
    assert ser.info["stripe_px_per_mm"] == pytest.approx(820.0 / 87.0)
    assert not any(ser.flags[k].any() for k in ("stripe_end_hidden", "patch_edge_hidden", "tape_off_track", "tape_no_reading"))


def slanted(s, angle_deg, noise=0.03, seed=0):
    """The same tapes, with the patch travelling at an angle to the stripe instead of along it."""
    stripe, patch = tape_arrays(s, noise=noise, seed=seed)
    a = np.radians(angle_deg)
    along = px_of(s) - X0                                         # pixels along the track from the reference point
    shift = along * (np.cos(a) - 1.0)                             # the track's run along the stripe is shorter
    for key in ("L", "R"):
        patch[key] = patch[key] + shift
    for key in ("T", "B"):
        patch[key] = patch[key] + along * np.sin(a)
    return stripe, patch


def test_tape_series_allows_for_a_patch_that_does_not_travel_along_the_stripe():
    stripe, patch = slanted(OUT_AND_BACK, 6.0)
    ser = measure.tape_series(stripe, patch, 34.0)
    assert ser.info["track_deg"] == pytest.approx(6.0, abs=0.05)
    assert ser.ok.all() and np.ptp(ser.native - OUT_AND_BACK) < 0.03
    # measured along the stripe alone, the travel would come out short by the cosine of the angle
    along_stripe = ser.native / ser.info["track_stretch"]
    assert np.ptp(along_stripe - OUT_AND_BACK) > 0.15


def test_tape_series_with_little_travel_takes_the_stripe_as_the_direction():
    stripe, patch = slanted(np.linspace(0.0, 2.0, 60), 6.0)
    ser = measure.tape_series(stripe, patch, 34.0)
    assert ser.info["track_deg"] is None and ser.info["track_stretch"] == 1.0 and ser.ok.all()


def test_tape_series_refuses_a_patch_that_travels_far_off_the_stripe():
    stripe, patch = slanted(OUT_AND_BACK, 40.0)
    ser = measure.tape_series(stripe, patch, 34.0)
    assert not ser.ok.any() and "40 degrees to the stripe" in ser.warnings[0]


def test_tape_series_reads_from_one_edge_when_the_other_is_hidden():
    stripe, patch = tape_arrays(OUT_AND_BACK, noise=0.03)
    patch["R"][40:46] = np.nan                                    # right edge could not be measured
    patch["R"][100:110] -= 22.0                                   # right edge under something with a soft outline
    patch["sR"][100:110] = 0.15
    patch["L"][200:206] += 30.0                                   # the same on the left
    patch["sL"][200:206] = 0.12
    ser = measure.tape_series(stripe, patch, 34.0)
    hidden = list(range(40, 46)) + list(range(100, 110)) + list(range(200, 206))
    assert ser.flags["patch_edge_hidden"].nonzero()[0].tolist() == hidden
    assert ser.ok.all() and np.ptp(ser.native - OUT_AND_BACK) < 0.03


def test_tape_series_gives_no_reading_when_it_cannot_tell_which_edge_is_wrong():
    stripe, patch = tape_arrays(OUT_AND_BACK, noise=0.03)
    patch["R"][100:110] -= 22.0                                   # something as sharp as the real edge covers it
    ser = measure.tape_series(stripe, patch, 34.0)
    assert np.isnan(ser.native[100:110]).all() and ser.flags["tape_no_reading"][100:110].all()
    assert ser.ok.sum() == 290 and np.ptp((ser.native - OUT_AND_BACK)[ser.ok]) < 0.03


def test_tape_series_is_not_fooled_by_something_fixed_at_the_end_of_the_travel():
    # beyond 15 mm the patch's leading edge slides under a rope and never comes out the other side, so
    # the measured right edge stays at the rope while the left edge, the true one, moves on to places
    # where no whole patch was ever seen
    stripe, patch = tape_arrays(OUT_AND_BACK, noise=0.03)
    shake = stripe["L"] - 1100.0
    rope = px_of(15.0 + 17.0) + shake
    under = patch["R"] > rope
    patch["R"] = np.where(under, rope, patch["R"])
    ser = measure.tape_series(stripe, patch, 34.0)
    beyond = OUT_AND_BACK > 15.5
    assert beyond.sum() > 30 and np.isnan(ser.native[beyond]).all() and ser.flags["tape_no_reading"][beyond].all()
    assert ser.ok[OUT_AND_BACK < 15.0].all()
    assert np.ptp((ser.native - OUT_AND_BACK)[ser.ok]) < 0.15
    # with a soft outline instead, the thing gives itself away and the other edge carries the reading
    patch["sR"] = np.where(under, 0.2, patch["sR"])
    ser = measure.tape_series(stripe, patch, 34.0)
    assert ser.ok.all() and np.ptp(ser.native - OUT_AND_BACK) < 0.15
    assert ser.flags["patch_edge_hidden"][beyond].all()


def test_tape_series_copes_with_a_hidden_stripe_end():
    stripe, patch = tape_arrays(OUT_AND_BACK, noise=0.03)
    stripe["R"][50:60] -= 140.0                                   # a hand over the right-hand end of the stripe
    stripe["L"][120:125] = np.nan
    ser = measure.tape_series(stripe, patch, 34.0)
    assert ser.flags["stripe_end_hidden"].nonzero()[0].tolist() == list(range(50, 60)) + list(range(120, 125))
    assert ser.ok.all() and np.ptp(ser.native - OUT_AND_BACK) < 0.03


def test_tape_series_drops_a_patch_that_is_off_its_track():
    stripe, patch = tape_arrays(OUT_AND_BACK, noise=0.03)
    for key in ("T", "B"):
        patch[key][70:74] += 15.0                                 # something else of the patch's colour, lower down
    ser = measure.tape_series(stripe, patch, 34.0)
    assert ser.flags["tape_off_track"].nonzero()[0].tolist() == [70, 71, 72, 73]
    assert np.isnan(ser.native[70:74]).all() and ser.ok.sum() == 296


def test_tape_series_needs_stripe_and_patch_together():
    stripe, patch = tape_arrays(np.linspace(0, 10, 30))
    patch["L"][3:] = np.nan
    patch["R"][3:] = np.nan
    ser = measure.tape_series(stripe, patch, 34.0)
    assert not ser.ok.any() and "only 3 frames" in ser.warnings[0]


# ---------------------------------------------------------------------------- joining two methods
def test_fuse_fills_the_gaps_of_the_first_method_on_its_own_scale():
    rng = np.random.default_rng(5)
    s = np.r_[np.linspace(0, 40, 200), np.linspace(40, 0, 200)]
    first = measure.Series("markers", s + rng.normal(0, 0.01, 400))
    second = measure.Series("tape", 1.004 * s + 7.0 + rng.normal(0, 0.01, 400))
    first.native[50:80] = np.nan
    first.native[305] = np.nan
    second.native[300:310] = np.nan
    native, method, info = measure.fuse(first, second)
    assert info["matched"] and info["filled"] == 30
    assert info["scale_ratio"] == pytest.approx(1 / 1.004, abs=5e-4)
    assert (method[50:80] == "tape").all() and method[0] == "markers" and method[305] == ""
    assert np.isnan(native[305]) and np.abs(native[50:80] - s[50:80]).max() < 0.06
    assert info["agreement_sigma_mm"] < 0.03


def test_fuse_without_enough_common_frames_keeps_the_first_method_only():
    first = measure.Series("markers", np.r_[np.arange(5.0), np.full(20, np.nan)])
    second = measure.Series("tape", np.r_[np.full(5, np.nan), np.arange(20.0)])
    native, method, info = measure.fuse(first, second)
    assert not info["matched"] and "Too few frames" in info["note"]
    assert np.isnan(native[5:]).all() and (method[5:] == "").all()
