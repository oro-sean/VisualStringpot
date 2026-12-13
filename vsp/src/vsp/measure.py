"""From per-frame detections to a position series in millimetres.

Each frame is measured on its own, but three things are learned from the whole
session before the millimetres are worked out:

* the direction of travel in the picture,
* how the scale (pixels per millimetre) changes along the travel, taken from the
  moving target's own size, so the ruler is always at the same distance from the
  camera as the thing being measured,
* what a good detection looks like, so frames that fail a size or position
  check are dropped instead of reported.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def mad_sigma(x) -> float:
    """Robust standard deviation: 1.4826 times the median absolute deviation."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan")
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def robust_line(x, y, tol, iterations=10):
    """Straight line y = a + b x through the points, ignoring points further than tol from the line.

    Returns (a, b, kept) or None when fewer than 3 points are usable.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.ptp(x[ok]) <= 0:
        return None
    # start from a fit that outliers cannot drag: a line through the medians of the lower and upper thirds
    order = np.argsort(x[ok])
    xs, ys = x[ok][order], y[ok][order]
    third = max(len(xs) // 3, 1)
    x1, y1 = np.median(xs[:third]), np.median(ys[:third])
    x2, y2 = np.median(xs[-third:]), np.median(ys[-third:])
    b = (y2 - y1) / (x2 - x1) if x2 > x1 else 0.0
    a = np.median(ys - b * xs)
    keep = ok
    for _ in range(iterations):
        keep = ok & (np.abs(y - (a + b * x)) < tol)
        if keep.sum() < 3 or np.ptp(x[keep]) <= 0:
            return None
        b, a = np.polyfit(x[keep], y[keep], 1)
    return float(a), float(b), keep


def integrate_scale(d, ka, kb):
    """Millimetres from the reference point to d pixels along the travel, for a scale of ka + kb d pixels per mm."""
    d = np.asarray(d, dtype=np.float64)
    if abs(kb) < 1e-12:
        return d / ka
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log1p(kb * d / ka) / kb


@dataclass
class Series:
    """One method's reading for every frame, with the session-level facts behind it."""
    method: str
    native: np.ndarray                           # mm along the travel from the session's reference point; NaN = no reading
    flags: dict = field(default_factory=dict)    # name -> boolean array
    info: dict = field(default_factory=dict)     # axis, scale model and other facts for the report
    columns: dict = field(default_factory=dict)  # per-frame numbers for the diagnostics file
    warnings: list = field(default_factory=list)

    @property
    def ok(self):
        return np.isfinite(self.native)


# ---------------------------------------------------------------------------- markers
SMALL_MARKER_PX = 60    # on the synthetic frames the scale held to 0.2 % down to 58 pixels and was 0.8 % out at 49


def marker_series(fixed, moving, size_mm, axis_deg=None, refined_fixed=None, refined_moving=None,
                  size_tol=0.02, perp_tol_px=None) -> Series:
    """fixed, moving: (n, 4, 2) corner arrays, NaN where a marker was not found."""
    fixed = np.asarray(fixed, dtype=np.float64)
    moving = np.asarray(moving, dtype=np.float64)
    n = len(fixed)
    has_f = np.isfinite(fixed).all(axis=(1, 2))
    has_m = np.isfinite(moving).all(axis=(1, 2))
    both = has_f & has_m
    ser = Series("markers", np.full(n, np.nan))
    ser.flags["no_fixed_marker"] = ~has_f
    ser.flags["no_moving_marker"] = ~has_m
    if both.sum() < 3:
        ser.warnings.append("Both markers were found together in only %d frames, so there is no marker series." % both.sum())
        ser.info["frames_with_both"] = int(both.sum())
        return ser
    c0, c1 = fixed.mean(1), moving.mean(1)
    rel = c1 - c0
    ref = np.median(rel[both], axis=0)

    # direction of travel in the picture
    centred = rel - ref
    ex_mean = np.nanmean(0.5 * ((moving[:, 1] - moving[:, 0]) + (moving[:, 2] - moving[:, 3]))[both], axis=0)
    marker_dir = ex_mean / np.linalg.norm(ex_mean)
    keep = both.copy()
    axis = marker_dir
    for _ in range(4):
        _, _, vt = np.linalg.svd(centred[keep] - np.median(centred[keep], axis=0), full_matrices=False)
        axis = vt[0]
        r = centred @ np.array([-axis[1], axis[0]])
        sig = mad_sigma(r[keep])
        keep = both & (np.abs(r - np.median(r[keep])) < 4 * sig + 0.5)
    d_try = centred @ axis
    span = float(np.percentile(d_try[keep], 98) - np.percentile(d_try[keep], 2))
    side_px = float(np.median(np.linalg.norm(moving[both][:, 1] - moving[both][:, 0], axis=1)))
    cross = mad_sigma((centred @ np.array([-axis[1], axis[0]]))[keep])
    enough = span > max(4.0, 10.0 * cross, 0.03 * side_px)
    if axis_deg is not None:
        a = np.radians(float(axis_deg))
        axis = np.array([np.cos(a), np.sin(a)])
        source = "config"
    elif enough:
        source = "session"
    else:
        axis = marker_dir
        source = "marker"
        ser.warnings.append("The moving marker travelled only %.1f pixels, too little to find the direction of travel, "
                            "so the marker's own edge was used as the direction. Set axis_deg in [markers] from a "
                            "session with more travel if this one matters." % span)
    # positive = to the right in the picture (or down, when the travel is closer to vertical)
    lead = 0 if abs(axis[0]) >= abs(axis[1]) else 1
    if axis[lead] < 0:
        axis = -axis
    normal = np.array([-axis[1], axis[0]])
    d = centred @ axis
    perp = centred @ normal

    # local scale along the travel, from the moving marker's own size and shape
    ex = 0.5 * ((moving[:, 1] - moving[:, 0]) + (moving[:, 2] - moving[:, 3])) / size_mm
    ey = 0.5 * ((moving[:, 3] - moving[:, 0]) + (moving[:, 2] - moving[:, 1])) / size_mm
    det = ex[:, 0] * ey[:, 1] - ex[:, 1] * ey[:, 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        ux = (ey[:, 1] * axis[0] - ey[:, 0] * axis[1]) / det
        uy = (-ex[:, 1] * axis[0] + ex[:, 0] * axis[1]) / det
        k = 1.0 / np.hypot(ux, uy)                               # pixels per mm along the travel
    good = both & np.isfinite(k)
    if refined_moving is not None:
        good &= np.asarray(refined_moving, dtype=bool)
    if good.sum() < 3:
        good = both & np.isfinite(k)
    k_med = float(np.median(k[good]))
    d_span = float(np.percentile(d[good], 98) - np.percentile(d[good], 2))
    ka, kb, model = k_med, 0.0, "constant"
    if d_span > 0.5 * side_px:
        fit = robust_line(d[good], k[good], 0.008 * k_med)
        if fit is not None:
            a_, b_, _ = fit
            lo, hi = np.nanmin(d[both]), np.nanmax(d[both])
            if a_ > 0 and abs(b_) * max(abs(lo), abs(hi)) < 0.5 * a_:
                ka, kb, model = a_, b_, "linear"
    k_model = ka + kb * d
    native = integrate_scale(d, ka, kb)

    # checks: a marker whose size or sideways position is off was not measured properly
    with np.errstate(invalid="ignore"):
        size_res = k / k_model - 1.0
    fside = np.mean([np.linalg.norm(fixed[:, (j + 1) % 4] - fixed[:, j], axis=1) for j in range(4)], axis=0)
    fside_med = float(np.median(fside[has_f]))
    with np.errstate(invalid="ignore"):
        fsize_res = fside / fside_med - 1.0
    pfit = robust_line(d[both], perp[both], max(2.0, 6 * cross)) if d_span > 0.5 * side_px else None
    perp_model = np.full(n, float(np.median(perp[both]))) if pfit is None else pfit[0] + pfit[1] * d
    perp_res = perp - perp_model
    if perp_tol_px is None:
        perp_tol_px = max(0.02 * side_px, 6 * mad_sigma(perp_res[both]), 1.5)
    with np.errstate(invalid="ignore"):
        bad_size = both & ((np.abs(size_res) > size_tol) | (np.abs(fsize_res) > size_tol))
        bad_perp = both & (np.abs(perp_res) > perp_tol_px)
    ser.flags["marker_size"] = bad_size
    ser.flags["marker_off_axis"] = bad_perp
    if refined_fixed is not None and refined_moving is not None:
        ser.flags["marker_unrefined"] = both & ~(np.asarray(refined_fixed, dtype=bool) & np.asarray(refined_moving, dtype=bool))
    valid = both & ~bad_size & ~bad_perp & np.isfinite(native)
    ser.native = np.where(valid, native, np.nan)
    ser.columns = dict(marker_d_px=d, marker_perp_px=perp, marker_scale_px_per_mm=k, marker_size_dev=size_res,
                       fixed_marker_px=fside, marker_native_mm=ser.native.copy())
    ser.info = dict(frames_with_both=int(both.sum()), frames_valid=int(valid.sum()), axis=[float(axis[0]), float(axis[1])],
                    axis_deg=float(np.degrees(np.arctan2(axis[1], axis[0]))), axis_source=source,
                    travel_px=float(d_span), reference_px=[float(ref[0]), float(ref[1])],
                    scale_model=model, scale_px_per_mm=float(ka), scale_slope_per_px=float(kb),
                    scale_at_ends_px_per_mm=[float(ka + kb * np.nanmin(d[both])), float(ka + kb * np.nanmax(d[both]))],
                    moving_marker_px=side_px, fixed_marker_px=fside_med,
                    fixed_marker_px_per_mm=fside_med / size_mm, cross_axis_sigma_px=float(mad_sigma(perp_res[both])),
                    size_tolerance=size_tol, perp_tolerance_px=float(perp_tol_px))
    smallest = min(side_px, fside_med)
    if smallest < SMALL_MARKER_PX:
        ser.warnings.append("The markers are small in the picture: the smaller one is about %.0f pixels across. Below about "
                            "%d pixels the scale starts to drift and frames drop out, so move the camera closer, print "
                            "bigger markers or record at a higher resolution." % (smallest, SMALL_MARKER_PX))
    return ser


# ---------------------------------------------------------------------------- tape
def _rolling_median(x, window):
    """Centred running median that skips NaN, with the ends and empty stretches filled from neighbours."""
    ser = pd.Series(np.asarray(x, dtype=np.float64))
    med = ser.rolling(window, center=True, min_periods=max(3, window // 10)).median()
    return med.interpolate(limit_direction="both").to_numpy()


def stripe_centre(left, right, tol_w, tol_home, window=301):
    """Centre of the fixed stripe in every frame, coping with one hidden end.

    The stripe does not move, so an end that is away from its usual place (beyond camera shake)
    is not the real end; the centre is then taken from the other end and the usual length.
    Returns (centre, length, repaired).
    """
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        w = right - left
        length = float(np.nanmedian(w))
        good = np.abs(w - length) <= tol_w
        home_l = _rolling_median(np.where(good, left, np.nan), window)
        home_r = _rolling_median(np.where(good, right, np.nan), window)
        dl = np.where(np.isfinite(left), np.abs(left - home_l), np.inf)
        dr = np.where(np.isfinite(right), np.abs(right - home_r), np.inf)
        use_l = ~good & (dl <= dr) & (dl < tol_home)
        use_r = ~good & (dr < dl) & (dr < tol_home)
    c = np.where(good, 0.5 * (left + right), np.nan)
    c = np.where(use_l, left + length / 2, c)
    c = np.where(use_r, right - length / 2, c)
    return c, length, use_l | use_r


@dataclass
class Ruler:
    """Millimetres along the travel as a function of pixel position, F(x)."""
    x0: float
    scale: float
    coef: np.ndarray
    tol_mm: float
    kept: np.ndarray

    @property
    def degree(self):
        return len(self.coef)

    def __call__(self, x):
        u = (np.asarray(x, dtype=np.float64) - self.x0) / self.scale
        return sum(c * u ** (j + 1) for j, c in enumerate(self.coef))

    def px_per_mm(self, x):
        u = (np.asarray(x, dtype=np.float64) - self.x0) / self.scale
        slope = sum((j + 1) * c * u ** j for j, c in enumerate(self.coef)) / self.scale     # mm per pixel
        return 1.0 / slope


def fit_ruler(xl, xr, width_mm, tol_px):
    """Find F so that F(right edge) - F(left edge) equals the patch's known width in every frame.

    Each edge of the patch is a fixed point on the moving part, so once F is known either edge
    gives the position, and the lens can change the scale along the travel as it likes.  F is a
    polynomial without a constant term; its degree grows with the travel that is there to pin it down.
    """
    xl = np.asarray(xl, dtype=np.float64)
    xr = np.asarray(xr, dtype=np.float64)
    ok = np.isfinite(xl) & np.isfinite(xr)
    if ok.sum() < 5:
        return None
    w_med = float(np.median((xr - xl)[ok]))
    if w_med <= 0:
        return None
    mid = 0.5 * (xl + xr)
    travel = float(np.percentile(mid[ok], 98) - np.percentile(mid[ok], 2))
    allx = np.r_[xl[ok], xr[ok]]
    x0, scale = float(np.median(allx)), float(max(0.5 * np.ptp(allx), 1.0))
    tol_mm = tol_px * width_mm / w_med
    top = 1 if travel < 0.25 * w_med else (2 if travel < w_med else 3)
    for deg in range(top, 0, -1):
        def basis(x):
            u = (x - x0) / scale
            return np.stack([u ** j for j in range(1, deg + 1)], -1)
        A = basis(xr) - basis(xl)
        coef = np.zeros(deg)
        coef[0] = width_mm / np.median(A[ok, 0])
        keep = ok
        failed = False
        for mult in (32, 16, 8, 4, 2, 1, 1, 1):
            keep = ok & (np.abs(A @ coef - width_mm) < mult * tol_mm)
            if keep.sum() < deg + 3:
                failed = True
                break
            coef = np.linalg.lstsq(A[keep], np.full(int(keep.sum()), width_mm), rcond=None)[0]
        if failed:
            continue
        ruler = Ruler(x0, scale, coef, tol_mm, keep)
        grid = np.linspace(allx.min(), allx.max(), 200)
        with np.errstate(divide="ignore", invalid="ignore"):
            k = ruler.px_per_mm(grid)
        if np.all(np.isfinite(k)) and np.all(k > 0) and k.max() < 3 * k.min():
            return ruler
    return None


CLEARLY = 1.25      # how much sharper one patch edge must be than the other to be trusted alone
TRACK_MAX = 0.58    # steepest track against the stripe that is allowed for: 30 degrees


def tape_series(stripe, patch, patch_width_mm, stripe_length_mm=None) -> Series:
    """stripe, patch: dicts of per-frame arrays with keys L, R, T, B, sL, sR (levelled-picture pixels).
    NaN marks an edge that could not be measured."""
    get = lambda d, k: np.asarray(d[k], dtype=np.float64)
    sl, sr = get(stripe, "L"), get(stripe, "R")
    pl, pr = get(patch, "L"), get(patch, "R")
    psl, psr = get(patch, "sL"), get(patch, "sR")
    n = len(sl)
    ser = Series("tape", np.full(n, np.nan))
    has_s = np.isfinite(sl) | np.isfinite(sr)
    has_p = np.isfinite(pl) | np.isfinite(pr)
    ser.flags["no_stripe"] = ~has_s
    ser.flags["no_patch"] = ~has_p
    whole = np.isfinite(sl) & np.isfinite(sr) & np.isfinite(pl) & np.isfinite(pr)
    if whole.sum() < 5:
        ser.warnings.append("Stripe and patch were measured together in only %d frames, so there is no tape series."
                            % int(whole.sum()))
        ser.info["frames_with_both"] = int(whole.sum())
        return ser
    tol = max(1.0, float(np.nanmedian(sr - sl)) / 820.0)      # tolerances were tuned on a stripe 820 pixels long
    centre, length, stripe_fixed = stripe_centre(sl, sr, 2.5 * tol, 12.0 * tol)
    shift = centre - np.nanmedian(centre)                      # camera shake along the stripe
    xl, xr = pl - shift, pr - shift
    ruler = fit_ruler(xl, xr, patch_width_mm, 1.0 * tol)
    if ruler is None:
        ser.warnings.append("The patch's width could not be turned into a scale, so there is no tape series.")
        return ser
    half = 0.5 * patch_width_mm
    with np.errstate(invalid="ignore"):
        from_l, from_r = ruler(xl) + half, ruler(xr) - half     # the patch centre in mm, from each edge
        agree = np.abs(from_r - from_l) <= ruler.tol_mm
        rl = np.nan_to_num(psl / np.nanmedian(psl[agree]), nan=0.0)
        rr = np.nan_to_num(psr / np.nanmedian(psr[agree]), nan=0.0)
        # When the edges disagree, something hides one of them, and geometry cannot say which: a patch
        # sliding under a fixed rope looks the same as a still patch with something creeping over its
        # other end.  So an edge is trusted alone only if it looks like a real edge, lies where the
        # ruler was fitted, and the other edge is missing or clearly less sharp.  Otherwise the frame
        # has no tape reading.
        lo, hi = np.min(xl[agree]) - 3.0 * tol, np.max(xr[agree]) + 3.0 * tol
        on_l = np.isfinite(xl) & (xl > lo) & (xl < hi)
        on_r = np.isfinite(xr) & (xr > lo) & (xr < hi)
        use_l = ~agree & on_l & (rl >= 0.6) & (~on_r | (rl >= CLEARLY * rr))
        use_r = ~agree & on_r & (rr >= 0.6) & (~on_l | (rr >= CLEARLY * rl))
    native = np.where(agree, 0.5 * (from_l + from_r), np.nan)
    native = np.where(use_l, from_l, native)
    native = np.where(use_r, from_r, native)
    native = np.where(np.isfinite(shift), native, np.nan)
    native = native - np.nanmedian(native)
    # sideways check: the patch must stay on its track relative to the stripe
    x_mid = 0.5 * (xl + xr)
    y_rel = 0.5 * (get(patch, "T") + get(patch, "B")) - 0.5 * (get(stripe, "T") + get(stripe, "B"))
    off = np.zeros(n, bool)
    yfit = robust_line(native[agree], y_rel[agree], 4.0 * tol) if np.isfinite(y_rel[agree]).sum() > 10 else None
    if yfit is not None:
        res = y_rel - (yfit[0] + yfit[1] * native)
        lim = max(6 * mad_sigma(res[agree]), 4.0 * tol)
        with np.errstate(invalid="ignore"):
            off = np.isfinite(native) & (np.abs(res) > lim)
        native = np.where(off, np.nan, native)
    w = pr - pl
    w_med = float(np.nanmedian(w[agree]))
    span = float(np.nanpercentile(x_mid[agree], 98) - np.nanpercentile(x_mid[agree], 2))
    # The ruler runs along the levelled stripe, but the patch need not travel along it.  The slope of
    # its track in the picture is the angle between the two, and a reading taken along the stripe is
    # short by the cosine of that angle.  The track can only be found when there is travel to show it.
    track_deg, stretch = None, 1.0
    if span >= 0.25 * w_med:
        tfit = robust_line(x_mid[agree], y_rel[agree], 4.0 * tol)
        if tfit is not None and abs(tfit[1]) <= TRACK_MAX:
            track_deg = float(np.degrees(np.arctan(tfit[1])))
            stretch = float(np.hypot(1.0, tfit[1]))
        elif tfit is not None:
            ser.warnings.append("The patch travels at %.0f degrees to the stripe in the picture, too far from it for the "
                                "tape to be measured, so there is no tape series. Check the boxes in [tape], or set "
                                "tilt_deg to the angle of the patch's long side." % abs(np.degrees(np.arctan(tfit[1]))))
            native = np.full(n, np.nan)
    native = native * stretch
    ser.native = native
    ser.flags["stripe_end_hidden"] = stripe_fixed
    ser.flags["patch_edge_hidden"] = (use_l | use_r) & np.isfinite(native)
    ser.flags["tape_off_track"] = off
    ser.flags["tape_no_reading"] = has_s & has_p & ~np.isfinite(native)
    k_mid = float(ruler.px_per_mm(np.nanmedian(x_mid[agree])))
    ser.columns = dict(stripe_left_px=sl, stripe_right_px=sr, patch_left_px=pl, patch_right_px=pr,
                       patch_width_px=w, tape_x_px=x_mid, tape_native_mm=native.copy())
    ser.info = dict(frames_with_both=int(whole.sum()), frames_valid=int(np.isfinite(native).sum()),
                    stripe_length_px=length, patch_width_px=w_med, travel_px=span,
                    scale_model="polynomial of degree %d" % ruler.degree, scale_px_per_mm=k_mid,
                    scale_at_ends_px_per_mm=[float(ruler.px_per_mm(np.nanmin(x_mid[agree]))),
                                             float(ruler.px_per_mm(np.nanmax(x_mid[agree])))],
                    stripe_ends_repaired=int(stripe_fixed.sum()), patch_edges_repaired=int((use_l | use_r).sum()),
                    width_tolerance_mm=float(ruler.tol_mm), track_deg=track_deg, track_stretch=stretch)
    if stripe_length_mm:
        ser.info["stripe_px_per_mm"] = length / stripe_length_mm
        ser.info["one_scale_error_pct"] = 100.0 * (k_mid / (length / stripe_length_mm) - 1.0)
    return ser


# ---------------------------------------------------------------------------- joining two methods
def fuse(primary: Series, secondary: Series):
    """Fill the frames the primary method missed with the secondary one, mapped onto the primary's scale.

    Returns (native, method names per frame, facts about the match).
    """
    n = len(primary.native)
    native = primary.native.copy()
    method = np.where(np.isfinite(native), primary.method, "").astype(object)
    info = dict(primary=primary.method, secondary=secondary.method, filled=0, matched=False)
    common = np.isfinite(primary.native) & np.isfinite(secondary.native)
    if common.sum() < 10:
        info["note"] = "Too few frames with both methods to match them (%d)." % int(common.sum())
        return native, method, info
    x, y = secondary.native, primary.native
    sig = max(mad_sigma((y - x)[common]), 0.02)
    span = float(np.ptp(x[common]))
    if span > 1.0:
        fit = robust_line(x[common], y[common], max(6 * sig, 0.3))
    else:
        fit = None
    if fit is None:
        a, b = float(np.median((y - x)[common])), 1.0
    else:
        a, b, _ = fit
    mapped = a + b * x
    res = (y - mapped)[common]
    fill = ~np.isfinite(native) & np.isfinite(mapped)
    native[fill] = mapped[fill]
    method[fill] = secondary.method
    info.update(matched=True, filled=int(fill.sum()), scale_ratio=float(b), offset_mm=float(a),
                agreement_sigma_mm=float(mad_sigma(res)), agreement_p95_mm=float(np.percentile(np.abs(res), 95)),
                frames_compared=int(common.sum()))
    return native, method, info
