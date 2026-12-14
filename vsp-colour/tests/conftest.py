"""A small synthetic scene with a known answer: an orange stripe on a dark block, and a green patch on a dark
arm that slides along it, turned a little, blurred and noisy, drawn at four times the size and shrunk so the
edges are anti-aliased."""
from __future__ import annotations

import math
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

W, H = 1200, 700
SS = 4
PX_PER_MM = 5.0
PATCH_MM = 30.0
TILT_DEG = 2.0
STRIPE_C = (760.0, 500.0)
STRIPE_LEN, STRIPE_H = 400.0, 60.0
ARM_Y = 260.0
PATCH_X0 = 420.0                # patch centre at travel 0, along the stripe's axis
PATCH_H = 80.0
ORANGE = (30, 95, 240)          # BGR
GREEN = (70, 225, 120)
DARK = (45, 45, 48)
DECK = (200, 205, 205)
ROPE = (22, 22, 26)

CROP = [20, 20, 1180, 680]
STRIPE_BOX = [540, 440, 980, 560]
PATCH_BOX = [330, 200, 510, 320]     # around the patch at travel 0


def _rot(pts, c, deg):
    a = math.radians(deg)
    ca, sa = math.cos(a), math.sin(a)
    p = np.asarray(pts, float) - c
    return np.stack([p[:, 0] * ca - p[:, 1] * sa, p[:, 0] * sa + p[:, 1] * ca], 1) + c


def _rect(img, cx, cy, w, h, colour, centre, deg):
    pts = [(cx - w / 2, cy - h / 2), (cx + w / 2, cy - h / 2), (cx + w / 2, cy + h / 2), (cx - w / 2, cy + h / 2)]
    p = _rot(pts, np.array(centre), deg) * SS
    cv2.fillPoly(img, [np.round(p * 16).astype(np.int32)], colour, cv2.LINE_8, shift=4)


def render(travel_mm: float, shade: float = 1.0, rope_x: float | None = None, seed: int = 0) -> np.ndarray:
    """BGR uint8 frame. `shade` multiplies the light on everything; `rope_x` draws a dark rope across the arm
    at that x (in the scene's own, untilted, coordinates)."""
    img = np.zeros((H * SS, W * SS, 3), np.uint8)
    img[:] = DECK
    c = STRIPE_C
    _rect(img, c[0], c[1], STRIPE_LEN + 80, STRIPE_H + 60, DARK, c, TILT_DEG)
    _rect(img, c[0], c[1], STRIPE_LEN, STRIPE_H, ORANGE, c, TILT_DEG)
    px = PATCH_X0 + travel_mm * PX_PER_MM
    _rect(img, px, ARM_Y, 520, PATCH_H + 60, DARK, c, TILT_DEG)
    _rect(img, px, ARM_Y, PATCH_MM * PX_PER_MM, PATCH_H, GREEN, c, TILT_DEG)
    if rope_x is not None:
        _rect(img, rope_x, ARM_Y, 14, 400, ROPE, c, TILT_DEG)
    # light mixes linearly: shrink and blur in linear light, then encode with the camera's gamma
    lin = (img.astype(np.float32) / 255.0) ** 2.2
    small = cv2.resize(lin, (W, H), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 1.2) * shade
    out = 255.0 * np.clip(small, 0, 1) ** (1 / 2.2)
    rng = np.random.default_rng(seed)
    out += rng.normal(0, 2.0, out.shape).astype(np.float32)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def truth_mm(travel_mm: float) -> float:
    """The patch's centre from the stripe's centre, along the stripe, in mm."""
    return (PATCH_X0 + travel_mm * PX_PER_MM - STRIPE_C[0]) / PX_PER_MM


def save(path: Path, bgr: np.ndarray, t: datetime):
    im = Image.fromarray(bgr[..., ::-1])
    ex = Image.Exif()
    ex.get_ifd(0x8769)[36867] = t.strftime("%Y:%m:%d %H:%M:%S")
    im.save(path, quality=95, exif=ex)


T0 = datetime(2026, 6, 14, 10, 0, 0)


def write_session(folder: Path, travels, shades=None, ropes=None, ruler="patch", extra="") -> Path:
    frames = folder / "photos"
    frames.mkdir(parents=True, exist_ok=True)
    for i, s in enumerate(travels):
        shade = 1.0 if shades is None else shades[i]
        rope = None if ropes is None else ropes[i]
        save(frames / f"G{i:07d}.JPG", render(s, shade, rope, seed=i), T0 + timedelta(seconds=i))
    cfg = folder / "session.toml"
    cfg.write_text(f'''
[input]
frames = "photos/*.JPG"
[region]
crop = {CROP}
[stripe]
box = {STRIPE_BOX}
length_mm = {STRIPE_LEN / PX_PER_MM}
[patch]
box = {PATCH_BOX}
length_mm = {PATCH_MM}
[colours]
clusters = 6
learn_frames = 4
[measure]
ruler = "{ruler}"
[output]
folder = "out"
check_every = 10
workers = 1
{extra}
''')
    return cfg


@pytest.fixture
def scene():
    import sys
    return sys.modules[__name__]
