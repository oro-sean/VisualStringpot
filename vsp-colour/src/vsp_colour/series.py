"""From per-frame tape ends to a time series in millimetres.

* The patch's own length is the ruler (or the stripe's, by choice). The patch is on the moving part, so it is at
  the distance from the camera of the thing being measured; the stripe can be nearer or further, and then its
  scale is wrong by the ratio of the distances. The patch's length in pixels is fitted as a straight line
  against where it is along the stripe, which takes out a scale that changes across a wide-angle picture, and
  millimetres are the integral of (patch length in mm / patch length in px) along the way.
* The position is the patch's centre measured from the stripe's centre, so a small knock to the camera
  moves both and cancels.
* Spikes are replaced by a running median and short gaps are filled; the untouched values stay beside them.
  This replaces the FFT filter of 2022, which flattened real movement and added ripple.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np

from .config import Config

NAN = float("nan")
HIDDEN_LOG_RATIO = math.log(1.6)     # an end's background this much darker than usual means it is hidden


@dataclass
class Series:
    time: list[datetime]
    files: list[str]
    quality: list[str]
    patch_c: np.ndarray
    stripe_c: np.ndarray
    u_px: np.ndarray
    raw_mm: np.ndarray
    clean_mm: np.ndarray
    position_mm: np.ndarray
    patch_w: np.ndarray
    stripe_w: np.ndarray
    info: dict = field(default_factory=dict)


def _robust_line(x, y, tol_frac):
    """Straight line through (x, y), refitted without points further than tol_frac of y from it."""
    keep = np.isfinite(x) & np.isfinite(y)
    if keep.sum() < 2:
        return None
    # start from the median length, so a few short readings bunched in one place cannot tilt the first line
    med = float(np.median(y[keep]))
    keep &= np.abs(y - med) <= max(tol_frac * med, 1e-9) * 2.0
    for _ in range(6):
        if keep.sum() < 2:
            return None
        if np.ptp(x[keep]) < 1e-6:
            coef = np.array([0.0, float(np.median(y[keep]))])
        else:
            coef = np.polyfit(x[keep], y[keep], 1)
        res = y - np.polyval(coef, x)
        lim = max(tol_frac * float(np.median(y[keep])), 3.0 * 1.4826 * float(np.median(np.abs(res[keep]))))
        new = np.isfinite(res) & (np.abs(res) <= lim)
        if (new == keep).all():
            break
        keep = new
    return coef, keep


def px_to_mm(x_from, x_to, coef, length_mm):
    """Integral of length_mm / w(x) dx from x_from to x_to, with w(x) = coef[0] * x + coef[1]."""
    b, a = float(coef[0]), float(coef[1])
    x_from, x_to = np.asarray(x_from, dtype=np.float64), np.asarray(x_to, dtype=np.float64)
    if abs(b) < 1e-9:
        return (x_to - x_from) * length_mm / a
    w0, w1 = a + b * x_from, a + b * x_to
    with np.errstate(invalid="ignore", divide="ignore"):
        return length_mm / b * np.log(w1 / w0)


def despike(t_s: np.ndarray, v: np.ndarray, window: int, limit: float):
    """Replace values further than `limit` from the running median of their `window` valid neighbours."""
    out = v.copy()
    spike = np.zeros(len(v), bool)
    ok = np.nonzero(np.isfinite(v))[0]
    half = window // 2
    if len(ok) < window:
        return out, spike
    vals = v[ok]
    pad = np.concatenate([np.repeat(vals[0], half), vals, np.repeat(vals[-1], half)])
    med = np.median(np.lib.stride_tricks.sliding_window_view(pad, window), axis=1)
    # a spike is away from the running median and from both of its neighbours; a value that agrees with a
    # neighbour is the start or end of a real move
    prev = np.concatenate([[np.inf], vals[:-1]])
    nxt = np.concatenate([vals[1:], [np.inf]])
    bad = (np.abs(vals - med) > limit) & (np.abs(vals - prev) > limit) & (np.abs(vals - nxt) > limit)
    out[ok[bad]] = med[bad]
    spike[ok[bad]] = True
    return out, spike


def fill_gaps(t_s: np.ndarray, v: np.ndarray, max_gap_s: float):
    out = v.copy()
    filled = np.zeros(len(v), bool)
    ok = np.isfinite(v)
    idx = np.nonzero(ok)[0]
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a > 1 and t_s[b] - t_s[a] <= max_gap_s:
            k = np.arange(a + 1, b)
            out[k] = np.interp(t_s[k], [t_s[a], t_s[b]], [v[a], v[b]])
            filled[k] = True
    return out, filled


def parse_time(s: str) -> datetime:
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y:%m:%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            pass
    raise ValueError(f"cannot read the time {s!r}; write it as \"YYYY-MM-DD HH:MM:SS\"")


def calibrate(cfg: Config, times: list[datetime], clean: np.ndarray):
    """(gain, offset, table) from the known positions; table rows are dicts for the report."""
    rows = []
    for k in cfg.known:
        t = parse_time(k.time)
        half = timedelta(seconds=cfg.hold_s / 2)
        sel = np.array([(t - half) <= ti <= (t + half) for ti in times], bool) & np.isfinite(clean)
        meas = float(np.median(clean[sel])) if sel.any() else NAN
        spread = float(np.ptp(clean[sel])) if sel.sum() > 1 else NAN
        rows.append(dict(time=k.time, known=k.mm, measured_raw=meas, frames=int(sel.sum()), spread=spread))
    good = [r for r in rows if math.isfinite(r["measured_raw"])]
    gain, offset = 1.0, 0.0
    fitted_gain = NAN
    if good:
        m = np.array([r["measured_raw"] for r in good])
        k = np.array([r["known"] for r in good])
        if len(good) >= 2 and np.ptp(m) > 1e-6:
            fitted_gain, fitted_off = np.polyfit(m, k, 1)
        if cfg.fit_gain and math.isfinite(fitted_gain):
            gain, offset = float(fitted_gain), float(fitted_off)
        else:
            offset = float(np.mean(k - m))
    if cfg.offset_mm is not None:
        offset = cfg.offset_mm
    for r in rows:
        r["measured"] = gain * r["measured_raw"] + offset
        r["error"] = r["measured"] - r["known"]
    return gain, offset, dict(rows=rows, fitted_gain=float(fitted_gain))


def build(cfg: Config, times: list[datetime], files: list[str], recs: list[dict]) -> Series:
    n = len(recs)
    g = lambda k: np.array([r.get(k, NAN) if r is not None else NAN for r in recs], dtype=np.float64)
    b = lambda k: np.array([bool(r.get(k, False)) if r is not None else False for r in recs])
    pL, pR, sL, sR = g("patch_L"), g("patch_R"), g("stripe_L"), g("stripe_R")
    p_found, s_found = b("patch_found"), b("stripe_found")
    tol = cfg.width_tolerance
    info = {}

    # stripe: centre from both ends; one end plus the usual length; else its usual place
    sw = sR - sL
    s_ref = float(np.nanmedian(sw)) if np.isfinite(sw).any() else NAN
    s_ok = np.isfinite(sw) & (np.abs(sw - s_ref) <= tol * s_ref)
    s_c = np.where(s_ok, 0.5 * (sL + sR), NAN)
    s_one = ~s_ok & s_found & (np.isfinite(sL) ^ np.isfinite(sR))
    s_c = np.where(s_one & np.isfinite(sL), sL + 0.5 * s_ref, s_c)
    s_c = np.where(s_one & np.isfinite(sR), sR - 0.5 * s_ref, s_c)
    s_home = float(np.nanmedian(s_c)) if np.isfinite(s_c).any() else NAN
    s_assumed = ~np.isfinite(s_c)
    s_c = np.where(s_assumed, s_home, s_c)
    info.update(stripe_len_px=s_ref, stripe_ok=int(s_ok.sum()), stripe_one_end=int(s_one.sum()),
                stripe_assumed=int(s_assumed.sum()), stripe_centre_px=s_home)

    # patch: its length in pixels as a straight line against where it is
    pw = pR - pL
    pc_full = 0.5 * (pL + pR)
    fit = _robust_line(pc_full, pw, tol)
    p_c = np.full(n, NAN)
    q = np.array(["missing"] * n, dtype=object)
    if fit is not None:
        coef, _ = fit
        w_at = lambda x: np.polyval(coef, x)
        p_ok = np.isfinite(pw) & (np.abs(pw - w_at(pc_full)) <= tol * w_at(pc_full))
        p_c[p_ok] = pc_full[p_ok]
        q[p_ok] = "ok"
        bgL, bgR = g("patch_bgL"), g("patch_bgR")
        with np.errstate(divide="ignore", invalid="ignore"):
            lr = np.log(bgL / bgR)
        lr_ok = lr[p_ok & np.isfinite(lr)]
        bg_ratio_ref = float(np.median(lr_ok)) if lr_ok.size else NAN
        # one end hidden (at the edge of the search band, or not placed): the other end and the fitted length
        for i in np.nonzero(~p_ok & p_found)[0]:
            l_good, r_good = math.isfinite(pL[i]), math.isfinite(pR[i])
            if l_good and not r_good:
                c = pL[i] + 0.5 * w_at(pL[i])
                p_c[i] = pL[i] + 0.5 * w_at(c)
                q[i] = "one_end"
            elif r_good and not l_good:
                c = pR[i] - 0.5 * w_at(pR[i])
                p_c[i] = pR[i] - 0.5 * w_at(c)
                q[i] = "one_end"
            elif l_good and r_good:
                # both ends placed but too close together: something dark lies across one of them. The
                # hidden end is the one whose background is darker than usual, compared with the other end,
                # so that light and shade on the whole patch cancel
                r = math.log(max(bgL[i], 1e-6) / max(bgR[i], 1e-6)) - bg_ratio_ref if math.isfinite(bg_ratio_ref) \
                    else 0.0
                if r < -HIDDEN_LOG_RATIO:
                    p_c[i] = pR[i] - 0.5 * w_at(pR[i] - 0.5 * w_at(pR[i]))
                    q[i] = "one_end"
                elif r > HIDDEN_LOG_RATIO:
                    p_c[i] = pL[i] + 0.5 * w_at(pL[i] + 0.5 * w_at(pL[i]))
                    q[i] = "one_end"
                else:
                    q[i] = "length_off"
        info.update(patch_len_fit=[float(coef[0]), float(coef[1])],
                    patch_len_px_at_stripe_centre=float(w_at(s_home)) if math.isfinite(s_home) else NAN)
    q[~p_found] = "missing"
    info.update(patch_ok=int((q == "ok").sum()), patch_one_end=int((q == "one_end").sum()),
                patch_length_off=int((q == "length_off").sum()), patch_missing=int((q == "missing").sum()))

    # millimetres from the stripe's centre
    u = p_c - s_c
    if cfg.ruler == "patch" and fit is not None:
        raw = px_to_mm(s_home, s_home + u, fit[0], cfg.patch.length_mm)
        info["mm_per_px_at_stripe_centre"] = cfg.patch.length_mm / float(np.polyval(fit[0], s_home))
    else:
        raw = u * (cfg.stripe.length_mm or NAN) / s_ref
        info["mm_per_px_at_stripe_centre"] = (cfg.stripe.length_mm or NAN) / s_ref

    t0 = times[0] if times else datetime(2000, 1, 1)
    t_s = np.array([(t - t0).total_seconds() for t in times], dtype=np.float64)
    clean, spike = despike(t_s, raw, cfg.spike_window, cfg.spike_mm)
    clean, filled = fill_gaps(t_s, clean, cfg.max_gap_s)
    q[spike] = "spike"
    q[filled] = "filled"
    q[(q == "ok") & s_assumed] = "no_stripe"

    gain, offset, cal = calibrate(cfg, times, clean)
    info.update(gain=gain, offset_mm=offset, calibration=cal)
    pos = gain * clean + offset
    return Series(times, files, list(q), p_c, s_c, u, gain * raw + offset, clean, pos, pw, sw, info)
