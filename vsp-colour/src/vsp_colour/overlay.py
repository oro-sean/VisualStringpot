"""Pictures to check the work: the learned segmentation, and frames with what was measured drawn on."""
from __future__ import annotations

import math

import cv2
import numpy as np

from .colours import Model, level
from .measure import segment

FONT = cv2.FONT_HERSHEY_SIMPLEX
STRIPE_TINT = (255, 160, 0)     # BGR, blue-ish, so it shows against orange
PATCH_TINT = (255, 0, 255)


def centre_colours(model: Model) -> np.ndarray:
    """BGR uint8 of each cluster centre, for drawing a picture of the clusters."""
    return np.clip(np.asarray(model.centre_bgr), 0, 255).astype(np.uint8)


def _text(img, s, org, scale=0.8, colour=(255, 255, 255)):
    cv2.putText(img, s, org, FONT, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, colour, 1 if scale < 0.7 else 2, cv2.LINE_AA)


def _shrink(img, max_w=1600):
    if img.shape[1] <= max_w:
        return img
    f = max_w / img.shape[1]
    return cv2.resize(img, (max_w, int(round(img.shape[0] * f))), interpolation=cv2.INTER_AREA)


def learn_picture(crop: np.ndarray, labels: np.ndarray, model: Model, region, boxes) -> np.ndarray:
    """Left: the sample frame with a pixel grid (full-frame numbers) and the boxes. Right: the colour clusters,
    with the stripe's clusters drawn blue and the patch's magenta."""
    left = crop.copy()
    x0, y0 = region[0], region[1]
    h, w = left.shape[:2]
    step = 100 if max(h, w) <= 1600 else 200
    for gx in range(int(math.ceil(x0 / step)) * step, x0 + w, step):
        cv2.line(left, (gx - x0, 0), (gx - x0, h), (255, 255, 255), 1)
        _text(left, str(gx), (gx - x0 + 3, 22), 0.6)
    for gy in range(int(math.ceil(y0 / step)) * step, y0 + h, step):
        cv2.line(left, (0, gy - y0), (w, gy - y0), (255, 255, 255), 1)
        _text(left, str(gy), (3, gy - y0 - 4), 0.6)
    for name, b, col in (("stripe", boxes[0], STRIPE_TINT), ("patch", boxes[1], PATCH_TINT)):
        cv2.rectangle(left, (b[0] - x0, b[1] - y0), (b[2] - x0, b[3] - y0), col, 3)
        _text(left, name + " box", (b[0] - x0, b[1] - y0 - 8), 0.8, col)
    cols = centre_colours(model)
    right = cols[labels]
    right[np.isin(labels, model.stripe.clusters)] = STRIPE_TINT
    right[np.isin(labels, model.patch.clusters)] = PATCH_TINT
    _text(right, f"{len(cols)} colour clusters; blue = stripe, magenta = patch", (10, h - 15), 0.8)
    return _shrink(np.hstack([left, right]), 2400)


def check_picture(crop: np.ndarray, model: Model, rec: dict, title: str) -> np.ndarray:
    """The levelled frame, segmented pixels tinted, the ends found drawn as lines."""
    lev = level(crop, model)
    out = lev.copy()
    for name, tint in (("stripe", STRIPE_TINT), ("patch", PATCH_TINT)):
        t = getattr(model, name)
        m = segment(lev, model, t)
        out[m] = (0.55 * out[m] + 0.45 * np.array(tint)).astype(np.uint8)
        x0, y0, x1, y1 = t.band
        cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), (200, 200, 200), 1)
        top, bot = rec.get(f"{name}_top"), rec.get(f"{name}_bottom")
        if top is None or not math.isfinite(top):
            continue
        for side in ("L", "R"):
            x = rec.get(f"{name}_{side}")
            if x is not None and math.isfinite(x):
                xi = int(round(x))
                cv2.line(out, (xi, int(top) - 25), (xi, int(bot) + 25), (255, 255, 255), 3)
                cv2.line(out, (xi, int(top) - 25), (xi, int(bot) + 25), tint, 1)
    _text(out, title, (12, 34), 1.0)
    return _shrink(out)
