"""Coloured tape: a fixed stripe and a moving patch, found by colour and measured at their edges.

The picture is turned so that the stripe is level, each tape is found inside
its own search band by hue and saturation, and its edges are then located to a
fraction of a pixel on colour profiles taken in linear light.

Why linear light: a blurred edge between bright tape and a dark background looks
shifted outwards in a normal (gamma-encoded) picture, and saturation makes it
worse, because a little bright tape mixed into a dark pixel still looks fully
coloured.  On the synthetic frames that widened the 34 mm patch by about
1.5 percent, which is a scale error of the same size when the patch is the ruler.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .markers import linear_lut


class TapeError(ValueError):
    """The tape could not be set up from the sample frame."""


@dataclass
class TargetRef:
    name: str
    hue: float                  # degrees, 0 to 360
    sat: float                  # 0 to 1
    hue_tol: float
    rows: tuple                 # search band in the levelled picture
    cols: tuple
    short: float                # short side of the tape in pixels, measured on the sample frame
    min_area: int = 0
    min_side: int = 8
    k_open: int = 5
    k_close: int = 41
    pad: int = 45
    gap: int = 5
    width: int = 10

    def scale_to(self, short: float, area: float):
        """Set the size-dependent parameters from the tape's size on the sample frame."""
        self.short = float(short)
        self.k_open = _odd(np.clip(short / 32.0, 3, 9))
        self.k_close = _odd(np.clip(0.26 * short, 5, 81))
        self.pad = self.k_close + 4
        self.min_side = int(max(8, round(0.125 * short)))
        self.min_area = int(0.2 * area)
        self.gap = int(max(3, round(0.03 * short)))
        self.width = int(max(5, round(0.06 * short)))


@dataclass
class TapeSetup:
    M: np.ndarray               # 2x3: full frame to levelled picture
    size: tuple                 # (width, height) of the levelled picture
    tilt_deg: float
    stripe: TargetRef
    patch: TargetRef
    gamma: float = 2.2
    sample: dict = field(default_factory=dict)      # what was measured on the sample frame

    def __post_init__(self):
        self.lut = linear_lut(self.gamma)
        self.Minv = cv2.invertAffineTransform(self.M)

    def to_frame(self, pts):
        """Points in the levelled picture back to full-frame pixels."""
        p = np.atleast_2d(np.asarray(pts, dtype=np.float64))
        return p @ self.Minv[:, :2].T + self.Minv[:, 2]


def _odd(v) -> int:
    v = int(round(float(v)))
    return v if v % 2 == 1 else v + 1


def _kernel(k: int):
    return cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))


def colour_features(bgr):
    """Hue in degrees, saturation and value in 0 to 1."""
    hsv = cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2HSV)
    return hsv[..., 0], hsv[..., 1], hsv[..., 2]


def hue_distance(h, ref):
    return np.abs(((h - ref + 180.0) % 360.0) - 180.0)


def circular_median(h):
    """Median of angles in degrees that copes with the wrap at 0/360 (red tape)."""
    r = np.radians(np.asarray(h, dtype=np.float64))
    m0 = np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean()))
    d = ((np.asarray(h, dtype=np.float64) - m0 + 180.0) % 360.0) - 180.0
    return float((m0 + np.median(d)) % 360.0)


def reference_colour(bgr_box, name="tape"):
    """Hue and saturation of the strongly coloured pixels in a rough box around a piece of tape."""
    if bgr_box.size == 0:
        raise TapeError("the %s box is outside the picture" % name)
    h, s, v = colour_features(bgr_box)
    thr = max(0.2, 0.6 * float(np.percentile(s, 90)))
    sel = (s > thr) & (v > 0.2)
    if sel.sum() < max(100, 0.1 * sel.size):
        raise TapeError("the %s box does not hold a strongly coloured area; check the box, or use brighter tape" % name)
    return circular_median(h[sel]), float(np.median(s[sel]))


def edges_1d(p, lo, hi, pad):
    """Positions where profile p crosses half of its plateau, searched outward from the coarse span [lo, hi]."""
    n = len(p)
    w = hi - lo
    core = p[lo + w // 4: hi - w // 4 + 1]
    if core.size < 3:
        return None
    plateau = float(np.median(core))
    if plateau <= 0.2:
        return None
    half = 0.5 * plateau
    a, b = max(lo - pad, 1), min(hi + pad, n - 2)
    idx = np.nonzero(p[a:b + 1] >= half)[0]
    if idx.size == 0:
        return None
    i, j = a + idx[0], a + idx[-1]
    dl = p[i] - p[i - 1]
    dr = p[j] - p[j + 1]
    left = i - (p[i] - half) / dl if dl > 1e-6 else float(i)
    right = j + (p[j] - half) / dr if dr > 1e-6 else float(j)
    g = np.abs(np.diff(p)) / plateau
    sl = float(g[max(i - 4, 0): i + 3].max())
    sr = float(g[max(j - 3, 0): j + 4].max())
    return left, right, sl, sr


EVEN = 0.3      # how much the cover may vary across the window that samples the tape's colour


def edge_linear(P, e, side, gap, width, core, reach):
    """One edge on a linear-light colour profile.

    P is (n, 3): mean linear colour at each position along the axis.  e is the approximate edge,
    side is -1 when the tape lies at larger positions (a left or top edge) and +1 otherwise.
    core is the tape's colour away from its edges.  The colour just outside the edge is measured
    locally, and the colour just inside as well, stepping further in (up to reach pixels) until the
    window holds nothing but tape, not something lying across it.  Each position is then turned into
    a cover fraction between the two colours, and the edge is where the cover crosses one half.
    Returns (position, sharpness) or None.
    """
    n = len(P)
    ei = int(round(e))
    oa, ob = (ei - gap - width, ei - gap) if side < 0 else (ei + gap, ei + gap + width)
    oa, ob = max(oa, 0), min(ob, n)
    if ob - oa < 3:
        return None
    bg = np.median(P[oa:ob], axis=0)
    ref = core - bg
    rr = float(ref @ ref)
    if rr < 1e-7:
        return None
    step = max(width // 2, 1)
    found = False
    for shift in range(0, reach + 1, step):
        if side < 0:
            ia, ib = ei + gap + shift, ei + gap + shift + width
        else:
            ia, ib = ei - gap - shift - width, ei - gap - shift
        ia, ib = max(ia, 0), min(ib, n)
        if ib - ia < 3:
            return None
        win = P[ia:ib]
        fg = np.median(win, axis=0)
        d = fg - bg
        dd = float(d @ d)
        if dd > 1e-8 and (d @ ref) >= 0.12 * rr and (d @ ref) >= 0.85 * np.sqrt(dd * rr):
            # the window must be tape all the way across: half tape and half rope would pass the
            # colour test with a diluted colour, and put the edge in the wrong place
            cover = (win - bg) @ d / dd
            if cover.max() - cover.min() <= EVEN:
                found = True
                break
    if not found:
        return None
    lo, hi = min(ia, oa), max(ib, ob)
    a = (P[lo:hi] - bg) @ d / dd
    if side < 0:
        idx = np.nonzero((a[:-1] < 0.5) & (a[1:] >= 0.5))[0]
    else:
        idx = np.nonzero((a[:-1] >= 0.5) & (a[1:] < 0.5))[0]
    if idx.size == 0:
        return None
    i = int(idx[np.argmin(np.abs(idx + 0.5 - (e - lo)))])
    pos = lo + i + (0.5 - a[i]) / (a[i + 1] - a[i])
    g = np.abs(np.diff(a))
    return float(pos), float(g[max(i - 3, 0): i + 4].max())


KEYS = ('L', 'R', 'T', 'B', 'sL', 'sR', 'sT', 'sB', 'Lc', 'Rc', 'Tc', 'Bc', 'fill', 'area')


def locate(sub_bgr, ref: TargetRef, lut):
    """Find one piece of tape in its search band and measure its four edges.

    Returns a dict with the keys in KEYS, or None when the tape is not there.  L, R, T, B are the
    edges (NaN when one cannot be measured), s* their sharpness, *c the coarse edges of the blob.
    """
    h_, s_, v_ = colour_features(sub_bgr)
    ok = (hue_distance(h_, ref.hue) <= ref.hue_tol) & (v_ >= 0.12)
    m = np.where(ok, s_ / ref.sat, 0.0).astype(np.float32)
    raw = (m > 0.5).astype(np.uint8)
    opened = cv2.morphologyEx(raw, cv2.MORPH_OPEN, _kernel(ref.k_open))
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, _kernel(ref.k_close))
    n, _, stats, _ = cv2.connectedComponentsWithStats(closed, 8)
    if n < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x0, y0, w, h, area = [int(v) for v in stats[k]]
    if area < ref.min_area or w < ref.min_side or h < ref.min_side:
        return None
    inside = opened[y0:y0 + h, x0:x0 + w] > 0
    if inside.sum() < 0.3 * ref.min_area:
        return None
    level = float(np.median(m[y0:y0 + h, x0:x0 + w][inside]))
    if level <= 0:
        return None
    ra, rb = y0 + h // 4, y0 + h - h // 4
    ca, cb = x0 + w // 4, x0 + w - w // 4
    ex = edges_1d(m[ra:rb, :].mean(axis=0) / level, x0, x0 + w - 1, ref.pad)
    ey = edges_1d(m[:, ca:cb].mean(axis=1) / level, y0, y0 + h - 1, ref.pad)
    if ex is None or ey is None:
        return None
    out = dict(Lc=ex[0], Rc=ex[1], Tc=ey[0], Bc=ey[1], fill=float(inside.mean()), area=float(area))
    # the edges themselves, on linear-light colour profiles through the middle of the tape
    px = lut[sub_bgr[ra:rb, :]].mean(axis=0)
    py = lut[sub_bgr[:, ca:cb]].mean(axis=1)
    core_x = np.median(px[ca:cb], axis=0)
    core_y = np.median(py[ra:rb], axis=0)
    for key, prof, e, side, core in (('L', px, ex[0], -1, core_x), ('R', px, ex[1], 1, core_x),
                                     ('T', py, ey[0], -1, core_y), ('B', py, ey[1], 1, core_y)):
        r = edge_linear(prof, e, side, ref.gap, ref.width, core, ref.pad)
        out[key] = np.nan if r is None else r[0]
        out['s' + key] = np.nan if r is None else r[1]
    return out


def find_tape(bgr, setup: TapeSetup) -> dict:
    """Measure both tapes in one frame.  Returns {'stripe': dict or None, 'patch': dict or None},
    positions in levelled-picture pixels."""
    level = cv2.warpAffine(bgr, setup.M, setup.size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out = {}
    for ref in (setup.stripe, setup.patch):
        r0, r1 = ref.rows
        c0, c1 = ref.cols
        res = locate(level[r0:r1, c0:c1], ref, setup.lut)
        if res is not None:
            for key in ('L', 'R', 'Lc', 'Rc'):
                res[key] += c0
            for key in ('T', 'B', 'Tc', 'Bc'):
                res[key] += r0
        out[ref.name] = res
    return out


def _clip_box(box, shape):
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    h, w = shape[:2]
    x0, x1 = sorted((min(max(x0, 0), w), min(max(x1, 0), w)))
    y0, y1 = sorted((min(max(y0, 0), h), min(max(y1, 0), h)))
    return x0, y0, x1, y1


def stripe_tilt(bgr, box, hue, sat):
    """Angle of the stripe's long axis in the picture, degrees (positive = turning clockwise on screen)."""
    x0, y0, x1, y1 = box
    m = int(0.5 * (y1 - y0)) + 10
    a0, b0 = max(x0 - m, 0), max(y0 - m, 0)
    crop = bgr[b0:y1 + m, a0:x1 + m]
    h, s, v = colour_features(crop)
    mask = ((hue_distance(h, hue) < 8) & (s > 0.5 * sat) & (v > 0.2)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _kernel(5))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n < 2:
        raise TapeError("could not find the stripe's colour near the stripe box on the sample frame")
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mo = cv2.moments((lab == k).astype(np.uint8), binaryImage=True)
    if mo['m00'] < 200:
        raise TapeError("the stripe found near the stripe box is too small to measure")
    return float(0.5 * np.degrees(np.arctan2(2 * mo['mu11'], mo['mu20'] - mo['mu02'])))


def make_setup(sample_bgr, stripe_box, patch_box, search, gamma=2.2, stripe_hue_tol=7.0, patch_hue_tol=12.0,
               tilt_deg=None) -> TapeSetup:
    """Work out colours, the levelling turn, search bands and size-dependent settings from one sample frame."""
    sb = _clip_box(stripe_box, sample_bgr.shape)
    pb = _clip_box(patch_box, sample_bgr.shape)
    se = _clip_box(search, sample_bgr.shape)
    if (se[2] - se[0]) < 20 or (se[3] - se[1]) < 20:
        raise TapeError("the search area is empty; give it as [x0, y0, x1, y1] in pixels of the full frame")
    s_hue, s_sat = reference_colour(sample_bgr[sb[1]:sb[3], sb[0]:sb[2]], "stripe")
    p_hue, p_sat = reference_colour(sample_bgr[pb[1]:pb[3], pb[0]:pb[2]], "patch")
    tilt = stripe_tilt(sample_bgr, sb, s_hue, s_sat) if tilt_deg is None else float(tilt_deg)
    # turn about the centre of the search area, on a canvas that holds all of it
    cx, cy = 0.5 * (se[0] + se[2]), 0.5 * (se[1] + se[3])
    M = cv2.getRotationMatrix2D((cx, cy), tilt, 1.0)
    corners = np.array([[se[0], se[1]], [se[2], se[1]], [se[2], se[3]], [se[0], se[3]]], dtype=np.float64)
    rc = corners @ M[:, :2].T + M[:, 2]
    mn = np.floor(rc.min(0))
    M[:, 2] -= mn
    size = (int(np.ceil(rc[:, 0].max() - mn[0])), int(np.ceil(rc[:, 1].max() - mn[1])))

    def band(box, limit_cols):
        pts = np.array([[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]], dtype=np.float64)
        q = pts @ M[:, :2].T + M[:, 2]
        bh = q[:, 1].max() - q[:, 1].min()
        bw = q[:, 0].max() - q[:, 0].min()
        my = max(30.0, 0.7 * bh)
        rows = (int(max(q[:, 1].min() - my, 0)), int(min(q[:, 1].max() + my, size[1])))
        if limit_cols:
            mx = max(30.0, 1.0 * bh)
            cols = (int(max(q[:, 0].min() - mx, 0)), int(min(q[:, 0].max() + mx, size[0])))
        else:
            cols = (0, size[0])
        return rows, cols, float(min(bw, bh)), float(bw * bh)

    refs = {}
    for name, box, hue, sat, tol, lim in (('stripe', sb, s_hue, s_sat, stripe_hue_tol, True),
                                          ('patch', pb, p_hue, p_sat, patch_hue_tol, False)):
        rows, cols, short, area = band(box, lim)
        if rows[1] - rows[0] < 12 or cols[1] - cols[0] < 12:
            raise TapeError("the %s box lies outside the search area" % name)
        ref = TargetRef(name, hue, sat, float(tol), rows, cols, short)
        ref.scale_to(short, area)
        refs[name] = ref
    setup = TapeSetup(M, size, tilt, refs['stripe'], refs['patch'], gamma)
    # measure both tapes on the sample frame, and size the filters from what is found
    first = find_tape(sample_bgr, setup)
    for name in ('stripe', 'patch'):
        r = first[name]
        if r is None:
            raise TapeError("the %s was not found on the sample frame; check its box and the search area" % name)
        w, h = r['Rc'] - r['Lc'], r['Bc'] - r['Tc']
        refs[name].scale_to(min(w, h), w * h)
    second = find_tape(sample_bgr, setup)
    for name in ('stripe', 'patch'):
        if second[name] is None:
            raise TapeError("the %s was lost on the sample frame after sizing the filters" % name)
    setup.sample = second
    return setup
