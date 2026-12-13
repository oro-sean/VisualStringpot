"""Check pictures: frames with what the tool found drawn on them."""
from __future__ import annotations

import os

import cv2
import numpy as np

from .frames import format_clock

# BGR colours, chosen to stand out on deck, tape and paper alike
FIXED = (255, 150, 30)        # blue
MOVING = (0, 170, 255)        # amber
STRIPE = (255, 255, 0)        # cyan
PATCH = (255, 0, 255)         # magenta
BOX = (60, 220, 60)           # green, for boxes typed in the config
INK = (255, 255, 255)
DARK = (25, 25, 25)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _shrink(img, max_width):
    h, w = img.shape[:2]
    if w <= max_width:
        return img.copy(), 1.0
    f = max_width / float(w)
    return cv2.resize(img, (max_width, int(round(h * f))), interpolation=cv2.INTER_AREA), f


def _poly(img, pts, colour, f, thick, closed=True):
    p = np.round(np.asarray(pts, dtype=np.float64) * f).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [p], closed, DARK, thick + 2, cv2.LINE_AA)
    cv2.polylines(img, [p], closed, colour, thick, cv2.LINE_AA)


def _label(img, text, org, scale, colour=INK, thick=1, backed=False):
    """Text with a dark outline, or on a dark plate when it may land on white paper."""
    x, y = int(org[0]), int(org[1])
    if backed:
        (tw, th), base = cv2.getTextSize(text, FONT, scale, thick)
        cv2.rectangle(img, (x - 3, y - th - 4), (x + tw + 3, y + base + 2), DARK, -1)
    else:
        cv2.putText(img, text, (x, y), FONT, scale, DARK, thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), FONT, scale, colour, thick, cv2.LINE_AA)


def _banner(img, text, scale, thick):
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thick)
    pad = int(8 * scale) + 4
    cv2.rectangle(img, (0, 0), (img.shape[1], th + base + 2 * pad), DARK, -1)
    cv2.putText(img, text, (pad, th + pad), FONT, scale, INK, thick, cv2.LINE_AA)


def draw_frame(img, res, i, max_width=1600):
    """The frame with markers, tape edges and the reading drawn on."""
    out, f = _shrink(img, max_width)
    thick = max(1, int(round(out.shape[1] / 800.0)))
    scale = out.shape[1] / 1600.0 * 0.8 + 0.2
    det = res.detections
    if det.fixed is not None:
        info = res.series["markers"].info if "markers" in res.series else {}
        for corners, colour, name in ((det.fixed[i], FIXED, "fixed"), (det.moving[i], MOVING, "moving")):
            if np.isfinite(corners).all():
                _poly(out, corners, colour, f, thick)
                c = corners.mean(0)
                cv2.circle(out, (int(round(c[0] * f)), int(round(c[1] * f))), 2 * thick + 1, colour, -1, cv2.LINE_AA)
                _label(out, name, (corners[:, 0].min() * f, corners[:, 1].min() * f - 6 * scale - 2), 0.6 * scale, colour, thick,
                       backed=True)
        if np.isfinite(det.moving[i]).all() and "axis" in info:
            c = det.moving[i].mean(0)
            a = np.array(info["axis"]) * 0.8 * info.get("moving_marker_px", 100.0)
            _poly(out, [c - a, c + a], MOVING, f, thick, closed=False)
    if det.stripe is not None and res.tape_setup is not None:
        from . import tape as _tape
        for arr, colour in ((det.stripe[i], STRIPE), (det.patch[i], PATCH)):
            v = dict(zip(_tape.KEYS, arr))
            if not np.isfinite(v["Lc"]):
                continue
            L = v["L"] if np.isfinite(v["L"]) else v["Lc"]
            R = v["R"] if np.isfinite(v["R"]) else v["Rc"]
            T = v["T"] if np.isfinite(v["T"]) else v["Tc"]
            B = v["B"] if np.isfinite(v["B"]) else v["Bc"]
            ext = 0.25 * (B - T)
            for x, measured in ((L, np.isfinite(v["L"])), (R, np.isfinite(v["R"]))):
                if measured:                                     # a measured edge: a long line through it
                    _poly(out, res.tape_setup.to_frame([[x, T - ext], [x, B + ext]]), colour, f, thick, closed=False)
            _poly(out, res.tape_setup.to_frame([[L, T], [R, T], [R, B], [L, B]]), colour, f, max(1, thick - 1))
    fr = res.source.frames[i]
    when = format_clock(fr.clock)[11:23] if fr.clock is not None else "%.1f s" % fr.t
    if np.isfinite(res.position[i]):
        reading = "%+.2f mm  (%s)" % (res.position[i], res.method[i])
    else:
        reading = "no reading"
    text = "%s   %s   %s   %s" % (fr.name, when, reading, res.quality[i])
    _banner(out, text, 0.7 * scale, thick)
    return out


def pick_frames(res, count):
    """Evenly spaced frames, plus a sample of the frames that were not read plainly."""
    n = len(res.source)
    even = sorted(set(np.linspace(0, n - 1, min(count, n)).astype(int).tolist()))
    odd = [i for i in range(n) if res.quality[i] != "ok" and i not in even]
    if len(odd) > 2 * count:
        odd = [odd[j] for j in np.linspace(0, len(odd) - 1, 2 * count).astype(int)]
    return sorted(set(even) | set(odd))


def write_overlays(res, folder, progress=None):
    os.makedirs(folder, exist_ok=True)
    for name in os.listdir(folder):                              # pictures from an earlier run would mislead
        if name.lower().endswith(".jpg"):
            os.remove(os.path.join(folder, name))
    picks = pick_frames(res, res.config.output.overlays)
    count = 0
    for i in picks:
        fr = res.source.frames[i]
        img = res.source.read(fr)
        if img is None:
            continue
        stem = os.path.splitext(fr.name)[0]
        tag = "" if res.quality[i] == "ok" else "_check"
        cv2.imwrite(os.path.join(folder, "%s%s.jpg" % (stem, tag)), draw_frame(img, res, i), [cv2.IMWRITE_JPEG_QUALITY, 88])
        count += 1
    return count


def grid_step(width):
    for step in (25, 50, 100, 200, 250, 500, 1000):
        if width / step <= 20:
            return step
    return 2000


def tape_edges(v):
    """Left, right, top, bottom of a piece of tape: the measured edge where there is one, else the rough one."""
    return [v[q] if np.isfinite(v[q]) else v[q + "c"] for q in ("L", "R", "T", "B")]


def tape_size(v):
    L, R, T, B = tape_edges(v)
    return R - L, B - T


def draw_preview(img, cfg, markers_found=None, tape_setup=None, tape_found=None, tape_error=None, width=(1600, 2400)):
    """A frame with a labelled pixel grid, the boxes from the config and whatever was found on it.

    Positions on the grid are in pixels of the full frame, so they can be typed straight into the config.
    Small frames are enlarged and big ones shrunk so that the labels stay readable.
    """
    h, w = img.shape[:2]
    f = float(np.clip(w, width[0], width[1])) / w
    out = img.copy() if f == 1.0 else cv2.resize(img, (int(round(w * f)), int(round(h * f))),
                                                 interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
    thick = max(1, int(round(out.shape[1] / 1000.0)))
    scale = out.shape[1] / 2400.0 * 0.6 + 0.3
    step = grid_step(w)
    for x in range(0, w, step):
        major = x % (2 * step) == 0
        xx = int(round(x * f))
        cv2.line(out, (xx, 0), (xx, out.shape[0]), (235, 235, 235) if major else (190, 190, 190), 1)
        if major:
            _label(out, str(x), (xx + 4, int(22 * scale) + 4), 0.75 * scale, thick=thick)
    for y in range(0, h, step):
        major = y % (2 * step) == 0
        yy = int(round(y * f))
        cv2.line(out, (0, yy), (out.shape[1], yy), (235, 235, 235) if major else (190, 190, 190), 1)
        if major and y > 0:
            _label(out, str(y), (4, yy - 5), 0.75 * scale, thick=thick)

    def box(b, name, colour, inside=False):
        x0, y0, x1, y1 = b
        _poly(out, [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], colour, f, thick)
        _label(out, name, (x0 * f + 4, y1 * f - 8 if inside else y1 * f + 22 * scale + 2), 0.6 * scale, colour, thick,
               backed=True)

    if cfg.markers is not None and cfg.markers.search is not None:
        box(cfg.markers.search, "markers search", BOX, inside=True)
    if cfg.tape is not None:
        box(cfg.tape.search, "tape search", BOX, inside=True)
        box(cfg.tape.stripe_box, "stripe_box", STRIPE)
        box(cfg.tape.patch_box, "patch_box", PATCH)
    for mid, corners in (markers_found or {}).items():
        role = "fixed" if cfg.markers and mid == cfg.markers.fixed_id else ("moving" if cfg.markers and mid == cfg.markers.moving_id else "")
        colour = FIXED if role == "fixed" else (MOVING if role == "moving" else INK)
        _poly(out, corners, colour, f, thick)
        side = float(np.mean([np.linalg.norm(corners[(k + 1) % 4] - corners[k]) for k in range(4)]))
        _label(out, "id %d %s %.0f px" % (mid, role, side), (corners[:, 0].min() * f, corners[:, 1].max() * f + 22 * scale + 2),
               0.6 * scale, colour, thick, backed=True)
    if tape_setup is not None and tape_found is not None:
        for name, colour in (("stripe", STRIPE), ("patch", PATCH)):
            v = tape_found[name]
            if v is None:
                continue
            L, R, T, B = tape_edges(v)
            quad = tape_setup.to_frame([[L, T], [R, T], [R, B], [L, B]])
            _poly(out, quad, INK, f, thick)
            mid = tape_setup.to_frame([[L, 0.5 * (T + B)]])[0]
            _label(out, "%s found %.0f x %.0f px" % (name, R - L, B - T), (mid[0] * f + 8, mid[1] * f + 6 * scale),
                   0.6 * scale, INK, thick)
    if tape_error:
        _label(out, tape_error[:110], (10, out.shape[0] - 14), 0.6 * scale, (80, 80, 255), thick)
    return out
