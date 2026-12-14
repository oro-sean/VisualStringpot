"""One frame: segment the two tapes by colour, then find their ends to a fraction of a pixel.

Segmentation (nearest learned colour cluster) says roughly where each tape is. The ends are then placed on a
colour profile along the levelled stripe axis, in linear light: each column's colour is written as a mix of
the tape's colour and the background's, and the end is where the mix is half and half. A blurred edge mixes
light linearly, so that point does not move with blur, exposure or the background's brightness; a threshold
on a segmentation mask or on a gamma-encoded picture does.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .colours import Model, TargetModel, features, level, nearest

NAN = float("nan")


def linear_lut(gamma: float) -> np.ndarray:
    return ((np.arange(256, dtype=np.float32) / 255.0) ** gamma).astype(np.float32)


def segment(lev: np.ndarray, model: Model, t: TargetModel) -> np.ndarray:
    """Bool mask of the tape's clusters inside its search band (False elsewhere)."""
    x0, y0, x1, y1 = t.band
    out = np.zeros(lev.shape[:2], bool)
    band = lev[y0:y1, x0:x1]
    # the mask only needs to say roughly where the tape is, so it is worked out at half size
    small = cv2.resize(band, ((x1 - x0 + 1) // 2, (y1 - y0 + 1) // 2), interpolation=cv2.INTER_AREA)
    lab = nearest(features(small, model.lightness_weight), model.centres_array())
    m = np.isin(lab, t.clusters).astype(np.uint8)
    out[y0:y1, x0:x1] = cv2.resize(m, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST) > 0
    return out


def _blob(mask: np.ndarray, t: TargetModel):
    k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, k3)
    kc = max(3, int(round(0.15 * t.ref_h)) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kc, kc)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return stats[k]


def _edge(prof: np.ndarray, cov: np.ndarray, coarse: int, step: int, max_blur: int, reach: int, bw: int = 5):
    """Where the tape/background mix is half and half, near the segmentation's last tape column `coarse`,
    going out in direction `step`.

    Both colours are taken close to the end: the tape's just inside the blur, so a shadow across the middle of
    the tape does not count, and the background's just past it, where the profile goes flat, so a dark block a
    few pixels beyond the tape counts as background and the light deck beyond the block does not.
    Returns (position, contrast, background brightness), position nan when the edge cannot be placed.
    """
    n = len(prof)
    # the tape's colour: the first few columns inside the blur that the segmentation calls tape all the way
    # across (a rope or a dark line across the tape is skipped)
    t0 = coarse - step * max_blur
    cols = []
    k = t0
    while 0 <= k < n and len(cols) < max(bw, max_blur // 2) and abs(k - t0) <= reach:
        if cov[k] >= 0.9:
            cols.append(k)
        k -= step
    if len(cols) < 3:
        return NAN, 0.0, NAN
    T = np.median(prof[cols], axis=0)
    start = cols[0]
    thr = 0.03 * float(np.linalg.norm(T)) + 0.004
    j = coarse
    for _ in range(max_blur):
        nxt = [j + step * k for k in range(5)]
        if nxt[-1] < 0 or nxt[-1] >= n:
            return NAN, 0.0, NAN
        steps = np.linalg.norm(np.diff(prof[nxt], axis=0), axis=1)
        if np.all(steps < thr):
            break
        j += step
    else:
        return NAN, 0.0, NAN
    b1 = j + step * bw
    lo, hi = min(j, b1), max(j, b1)
    if lo < 0 or hi >= n:
        return NAN, 0.0, NAN
    B = np.median(prof[lo:hi + 1], axis=0)
    d = T - B
    dd = float(d @ d)
    contrast = math.sqrt(dd)
    bg = float(B.mean())
    if contrast < 0.02:
        return NAN, contrast, bg
    # mix fraction from the background inwards; the end is the first half-way crossing met from outside,
    # so a dark line across the tape (a rope, a shadow edge) is not taken for its end
    idx = np.arange(j, start - step, -step)
    alpha = ((prof[idx] - B) @ d) / dd
    above = np.nonzero(alpha >= 0.5)[0]
    if above.size == 0 or above[0] == 0:
        return NAN, contrast, bg
    i = above[0]
    ai, ap = alpha[i], alpha[i - 1]
    frac = (0.5 - ap) / (ai - ap) if ai != ap else 0.5
    pos = float(idx[i - 1] - step * frac)
    if abs(pos - coarse) > max_blur + 2:
        # the colour edge is well inside the tape's outline: something lies across the end of the tape
        return NAN, contrast, bg
    return pos, contrast, bg


def measure_target(lev: np.ndarray, lin: np.ndarray, model: Model, t: TargetModel) -> dict:
    """Ends of one tape along the levelled x axis. Keys: L, R, top, bottom, area, cL, cR, bgL, bgR, touchL, touchR, found."""
    out = dict(L=NAN, R=NAN, top=NAN, bottom=NAN, area=0, cL=0.0, cR=0.0, bgL=NAN, bgR=NAN,
               touchL=False, touchR=False, found=False)
    mask = segment(lev, model, t)
    st = _blob(mask, t)
    if st is None:
        return out
    x, y, w, h, area = (int(v) for v in st)
    out.update(top=float(y), bottom=float(y + h), area=area)
    if area < 0.3 * t.ref_area or not 0.6 * t.ref_h <= h <= 1.4 * t.ref_h or w < 0.15 * t.ref_w:
        return out
    out["found"] = True
    bx0, _, bx1, _ = t.band
    out["touchL"] = x <= bx0 + 1
    out["touchR"] = x + w >= bx1 - 1
    r0, r1 = y + h // 4, y + h - h // 4
    prof = lin[r0:r1].mean(axis=0)                  # (width, 3) mean linear colour per column
    blur = int(min(max(12, round(0.05 * t.ref_w)), w // 3))
    cov = mask[r0:r1].mean(axis=0)                  # share of each column the segmentation calls tape
    reach = w // 2
    if not out["touchL"]:
        out["L"], out["cL"], out["bgL"] = _edge(prof, cov, x, -1, blur, reach)
    if not out["touchR"]:
        out["R"], out["cR"], out["bgR"] = _edge(prof, cov, x + w - 1, +1, blur, reach)
    return out


def measure_frame(crop: np.ndarray, model: Model, lut: np.ndarray) -> dict:
    """Both tapes on one cropped frame. Flat dict: stripe_L, stripe_R, ..., patch_L, ..."""
    lev = level(crop, model)
    lin = lut[lev]
    rec = {}
    for name in ("stripe", "patch"):
        r = measure_target(lev, lin, model, getattr(model, name))
        for k, v in r.items():
            rec[f"{name}_{k}"] = v
    return rec
