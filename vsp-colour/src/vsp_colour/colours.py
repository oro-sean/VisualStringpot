"""Colour segmentation: k-means colour clusters learned once from a few frames, then used on every frame.

This keeps the idea of the 2022 notebooks (cluster the colours, take the stripe's and the patch's clusters)
and changes how it is used:

* The clusters are learned once, from a handful of frames spread over the session, instead of being
  re-clustered over the whole session at once. Every frame is then labelled by its nearest cluster centre,
  so one frame never changes another frame's result and memory does not grow with the session.
* The clusters for the stripe and the patch are picked from the pixels inside the rough boxes in the config,
  not by the size of a cluster or by a hand-typed colour.
* Colours are compared by chromaticity, with brightness weighted down, so shade moves a pixel much less than
  a change of colour does. The 2022 code used r-g chromaticity for the same reason.
* Full resolution. The notebooks shrank every photo by 10 on each side, about 1 mm per pixel; edges are now
  found to a fraction of a full-size pixel (see measure.py).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from .config import Config, ConfigError
from .frames import Frame, read_crop

LEARN_PIXELS = 400_000          # pixels fed to k-means, all learn frames together


_LIN = ((np.arange(256, dtype=np.float32) / 255.0) ** 2.2).astype(np.float32)
_LSTAR = (np.where(_LIN > 0.008856, 116.0 * np.cbrt(_LIN) - 16.0, 903.3 * _LIN)).astype(np.float32)


def features(bgr: np.ndarray, lightness_weight: float) -> np.ndarray:
    """(h, w, 3) float32: r and g chromaticity of linear light (times 100), and lightness times the weight.

    Chromaticity, r = R / (R + G + B), does not change when the light on a surface gets brighter or dimmer,
    so a tape in shade keeps its place; the 2022 notebooks used it for the same reason. The lightness term
    keeps black and white apart, and a small floor on R + G + B pulls very dark pixels, whose chromaticity is
    mostly noise, towards zero.
    """
    lin = _LIN[bgr]
    s = lin.sum(axis=2) + 0.03
    out = np.empty(bgr.shape[:2] + (3,), np.float32)
    out[..., 0] = 100.0 * lin[..., 2] / s
    out[..., 1] = 100.0 * lin[..., 1] / s
    out[..., 2] = lightness_weight * _LSTAR[cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)]
    return out


def nearest(feat: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """Label of the nearest centre for each pixel. feat (..., 3), centres (k, 3)."""
    f = feat.reshape(-1, 3)
    c = centres.astype(np.float32)
    d = (c * c).sum(1)[None, :] - 2.0 * (f @ c.T)
    return d.argmin(1).astype(np.uint8).reshape(feat.shape[:-1])


def lab_of(bgr) -> np.ndarray:
    """CIELAB (L*, a*, b*) of BGR uint8 colours, shape (k, 3)."""
    b = np.asarray(bgr, dtype=np.float32).reshape(1, -1, 3) / 255.0
    return cv2.cvtColor(b, cv2.COLOR_BGR2Lab)[0]


def chroma(lab) -> float:
    return float(math.hypot(lab[1], lab[2]))


def hue_deg(lab) -> float:
    return math.degrees(math.atan2(lab[2], lab[1])) % 360.0


def _hue_diff(a, b) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


@dataclass
class TargetModel:
    clusters: list[int]             # cluster labels that count as this tape
    band: tuple[int, int, int, int] # search band in the levelled picture: x0, y0, x1, y1
    ref_w: float                    # size on the sample frame, levelled pixels
    ref_h: float
    ref_area: float
    colour_bgr: tuple[int, int, int]


@dataclass
class Model:
    centres: list[list[float]]
    centre_bgr: list[list[int]]     # average colour of each cluster's pixels, for choosing and drawing
    lightness_weight: float
    angle_deg: float                # the stripe's tilt in the photo; the picture is turned by this to level it
    M: list[list[float]]            # 2x3: crop pixels to levelled pixels
    size: tuple[int, int]           # (width, height) of the levelled picture
    stripe: TargetModel
    patch: TargetModel
    learned_from: list[str]

    def centres_array(self) -> np.ndarray:
        return np.asarray(self.centres, dtype=np.float32)

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Model":
        d = dict(d)
        for k in ("stripe", "patch"):
            t = dict(d[k])
            t["band"], t["colour_bgr"] = tuple(t["band"]), tuple(t["colour_bgr"])
            d[k] = TargetModel(**t)
        d["size"] = tuple(d["size"])
        return Model(**d)


def level(crop: np.ndarray, model: Model) -> np.ndarray:
    """Turn the crop so that the stripe is level."""
    return cv2.warpAffine(crop, np.asarray(model.M), tuple(model.size), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def levelling(w: int, h: int, angle_deg: float):
    """Rotation about the crop's centre onto a canvas big enough to hold all of it."""
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(math.ceil(w * c + h * s)), int(math.ceil(w * s + h * c))
    M[0, 2] += nw / 2.0 - w / 2.0
    M[1, 2] += nh / 2.0 - h / 2.0
    return M, (nw, nh)


def to_levelled(M, pts) -> np.ndarray:
    p = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    return p @ np.asarray(M)[:, :2].T + np.asarray(M)[:, 2]


def to_crop(M, pts) -> np.ndarray:
    return to_levelled(cv2.invertAffineTransform(np.asarray(M, dtype=np.float64)), pts)


def _box_in_crop(box, region):
    return box[0] - region[0], box[1] - region[1], box[2] - region[0], box[3] - region[1]


def largest_component(mask: np.ndarray):
    """(bool mask of the largest 8-connected blob, its stats row) or (None, None)."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n < 2:
        return None, None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return lab == k, stats[k]


def principal_angle(mask: np.ndarray) -> float:
    """Angle in degrees of the long axis of a blob, image axes (y down), in (-90, 90]."""
    ys, xs = np.nonzero(mask)
    pts = np.stack([xs, ys], 1).astype(np.float64)
    pts -= pts.mean(0)
    vals, vecs = np.linalg.eigh(pts.T @ pts)
    vx, vy = vecs[:, int(np.argmax(vals))]       # eigenvectors are columns
    a = math.degrees(math.atan2(vy, vx))
    if a <= -90:
        a += 180
    if a > 90:
        a -= 180
    return a


def _pick(labels_box: np.ndarray, centre_bgr, name: str) -> list[int]:
    lab = lab_of(centre_bgr)
    centres = lab
    counts = np.bincount(labels_box.ravel(), minlength=len(centres)).astype(np.float64)
    ch = np.array([chroma(c) for c in centres])
    score = counts * ch
    p = int(np.argmax(score))
    if counts[p] < 0.15 * labels_box.size or ch[p] < 12:
        raise ConfigError(f"the {name} box does not hold a strongly coloured area that k-means could separate; "
                          f"check {name}.box on the sample frame, or try more colours.clusters")
    # clusters of the same hue and at least half the colourfulness are the same tape in shade or glare,
    # learned from other frames even when the sample frame has none of them
    picked = [p]
    for k in range(len(centres)):
        if k != p and ch[k] >= 0.5 * ch[p] and _hue_diff(hue_deg(centres[k]), hue_deg(centres[p])) <= 20:
            picked.append(k)
    return sorted(picked)


def _clean(mask: np.ndarray) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, k)


def learn(cfg: Config, frames: list[Frame], log=print) -> tuple[Model, dict]:
    """Learn the colour clusters, pick the tapes' clusters and the stripe's tilt. Returns the model and pictures."""
    if not frames:
        raise ConfigError(f"no photos match {cfg.frames_glob()}")
    if not 0 <= cfg.sample_frame < len(frames):
        raise ConfigError(f"input.sample_frame is {cfg.sample_frame} but there are {len(frames)} photos")
    n = min(cfg.learn_frames, len(frames))
    idx = sorted(set([cfg.sample_frame] + [int(i) for i in np.linspace(0, len(frames) - 1, n)]))
    crops = [read_crop(frames[i].path, cfg.region) for i in idx]
    h, w = crops[0].shape[:2]

    # k-means on a shrunk copy of each learn frame
    per = LEARN_PIXELS / len(crops)
    f = min(1.0, math.sqrt(per / (h * w)))
    data, pix = [], []
    for c in crops:
        small = cv2.resize(c, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
        data.append(features(small, cfg.lightness_weight).reshape(-1, 3))
        pix.append(small.reshape(-1, 3))
    data = np.concatenate(data).astype(np.float32)
    pix = np.concatenate(pix).astype(np.float64)
    cv2.setRNGSeed(12345)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 0.05)
    _, klab, centres = cv2.kmeans(data, cfg.clusters, None, crit, 4, cv2.KMEANS_PP_CENTERS)
    centres = centres.astype(np.float32)
    klab = klab.ravel()
    centre_bgr = [[int(round(v)) for v in (pix[klab == k].mean(0) if (klab == k).any() else (0, 0, 0))]
                  for k in range(cfg.clusters)]
    log(f"learned {cfg.clusters} colour clusters from {len(crops)} frames")

    # the tapes' clusters, from the boxes on the sample frame
    sample = crops[idx.index(cfg.sample_frame)]
    sfeat = features(sample, cfg.lightness_weight)
    slab = nearest(sfeat, centres)
    sets = {}
    for name, t in (("stripe", cfg.stripe), ("patch", cfg.patch)):
        x0, y0, x1, y1 = _box_in_crop(t.box, cfg.region)
        sets[name] = _pick(slab[y0:y1, x0:x1], centre_bgr, name)
    if set(sets["stripe"]) & set(sets["patch"]):
        raise ConfigError("the stripe and the patch fell into the same colour cluster; "
                          "check the two boxes, or try more colours.clusters")

    # tilt of the stripe, median over the learn frames
    sx0, sy0, sx1, sy1 = _box_in_crop(cfg.stripe.box, cfg.region)
    mx, my = (sx1 - sx0) // 2, (sy1 - sy0) // 2
    angles = []
    for c in crops:
        lab = nearest(features(c, cfg.lightness_weight), centres)
        m = np.zeros(lab.shape, bool)
        ys, xs = slice(max(0, sy0 - my), sy1 + my), slice(max(0, sx0 - mx), sx1 + mx)
        m[ys, xs] = np.isin(lab[ys, xs], sets["stripe"])
        blob, st = largest_component(_clean(m))
        if blob is not None and st[cv2.CC_STAT_AREA] > 0.3 * (sx1 - sx0) * (sy1 - sy0) * 0.5:
            angles.append(principal_angle(blob))
    if not angles:
        raise ConfigError("the stripe was not found inside stripe.box on the learn frames")
    angle = float(np.median(angles))
    M, size = levelling(w, h, angle)
    log(f"the stripe is tilted {angle:+.2f} degrees in the photo (median of {len(angles)} frames)")

    # search bands and reference sizes, in the levelled sample frame
    lev = cv2.warpAffine(slab, M, size, flags=cv2.INTER_NEAREST, borderValue=255)
    models = {}
    for name, t in (("stripe", cfg.stripe), ("patch", cfg.patch)):
        x0, y0, x1, y1 = _box_in_crop(t.box, cfg.region)
        corners = to_levelled(M, [(x0, y0), (x1, y0), (x0, y1), (x1, y1)])
        bx0, by0 = corners.min(0)
        bx1, by1 = corners.max(0)
        m = (by1 - by0) * 0.5
        if name == "stripe":
            band = (bx0 - m, by0 - m, bx1 + m, by1 + m)
        else:
            band = (0, by0 - m, size[0], by1 + m)
        band = (int(max(0, band[0])), int(max(0, band[1])), int(min(size[0], band[2])), int(min(size[1], band[3])))
        inbox = np.zeros(lev.shape, bool)
        inbox[int(by0):int(by1) + 1, int(bx0):int(bx1) + 1] = True
        blob, st = largest_component(_clean(np.isin(lev, sets[name]) & inbox))
        if blob is None:
            raise ConfigError(f"the {name} was not found inside {name}.box on the sample frame")
        colour = np.median(sample[np.isin(slab, sets[name])], axis=0)
        models[name] = TargetModel(sets[name], band, float(st[cv2.CC_STAT_WIDTH]), float(st[cv2.CC_STAT_HEIGHT]),
                                   float(st[cv2.CC_STAT_AREA]), tuple(int(v) for v in colour))
        log(f"{name}: clusters {sets[name]}, about {st[cv2.CC_STAT_WIDTH]} x {st[cv2.CC_STAT_HEIGHT]} px "
            f"on the sample frame, colour (BGR) {models[name].colour_bgr}")

    model = Model(centres.tolist(), centre_bgr, cfg.lightness_weight, angle, M.tolist(), size,
                  models["stripe"], models["patch"], [frames[i].path for i in idx])
    return model, {"sample": sample, "labels": slab}
