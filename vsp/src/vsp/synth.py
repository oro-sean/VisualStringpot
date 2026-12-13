"""Synthetic frames with a known answer, used as the tool's test bench.

The scene is a stand-in for a deck camera looking at a mast gate gauge: a fixed
orange stripe and a fixed marker on the deck, and a green patch and a marker on
an arm that slides along a line.  The camera is a wide-angle (equidistant
fisheye) lens, and the arm sits 30 mm further from the camera than the deck
targets, so one scale for the whole picture is wrong by about 12 percent.
Lighting, exposure, shadows, glare, water drops, a rope and passing objects are
all simulated, and every frame is written with its true travel in millimetres.

The frames are a model, not the boat.  They prove that the arithmetic is right
and show how the tool behaves when things go wrong; they cannot prove accuracy
on real photographs.  That is what the dock test is for.
"""
from __future__ import annotations

import json
import math
import multiprocessing
import os

import cv2
import numpy as np
from PIL import ExifTags, Image

GAMMA = 2.2                  # the frames are encoded with a plain power law

# Reference camera.  A scene rendered with scale=1 is the 2400 x 1300 crop the
# benchmark in the project report was run on; other scales shrink the picture.
REF_W, REF_H = 2400, 1300
REF_F = 1870.0               # equidistant fisheye focal length in pixels
REF_CX, REF_CY = 1000.0, 400.0

# Scene geometry in millimetres.
STRIPE_LEN = 87.0
STRIPE_HALF_H = 8.5
PATCH_HALF = (17.0, 10.5)    # half size of the green patch: 34 mm along the travel
TAG_SIDE = 22.0              # side of the black square of each marker
DEPTH_GAP = 30.0             # the arm plane is this much further from the camera
ALPHA = math.radians(2.0)    # travel direction against the stripe axis
BETA = math.radians(-2.5)    # rotation of the arm body against the stripe axis
TAG_M = (-42.0, 0.0)         # centre of the moving marker, in arm coordinates
TAG_F = (20.0, -38.0)        # centre of the fixed marker, in stripe-plane coordinates
FIXED_ID, MOVING_ID = 0, 1
ROPE_AT_MM = 34.0            # the patch's leading edge goes behind a rope beyond this travel

TAG_DROPLETS = [(-50.2, -6.1, 1.1), (-32.4, 7.6, 1.3), (-40.1, -10.4, 0.9), (-52.7, 9.9, 1.2), (-44.0, 2.0, 0.8)]
STRIPE_DROPLETS = [(-42.6, -3.0, 1.4), (-30.0, 4.1, 1.0), (-11.0, -5.2, 1.3), (14.5, 2.0, 0.9), (37.8, 6.2, 1.1),
                   (43.1, -2.2, 1.2), (2.0, 7.9, 1.0)]
DROPLETS = [(-9.5, -4.0, 1.3), (-3.0, 5.5, 0.9), (4.2, -6.1, 1.5), (9.0, 2.2, 1.1), (12.5, -2.5, 0.8),
            (-13.0, 6.8, 1.0), (1.0, 0.5, 0.7), (15.6, 7.4, 1.2), (-16.2, -7.5, 1.4)]

SCHEDULES = ("dock", "bench", "parked")


def lin(rgb):
    return (np.asarray(rgb, dtype=np.float32) / 255.0) ** GAMMA


def rot(yaw, pitch, roll):
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return ry @ rx @ rz


def sd_box(x, y, cx, cy, hx, hy):
    dx = np.abs(x - cx) - hx
    dy = np.abs(y - cy) - hy
    return np.minimum(np.maximum(dx, dy), 0) + np.hypot(np.maximum(dx, 0), np.maximum(dy, 0))


def sd_circle(x, y, cx, cy, r):
    return np.hypot(x - cx, y - cy) - r


def sd_capsule(x, y, ax, ay, bx, by, r):
    pax, pay = x - ax, y - ay
    bax, bay = bx - ax, by - ay
    h = np.clip((pax * bax + pay * bay) / (bax * bax + bay * bay), 0, 1)
    return np.hypot(pax - bax * h, pay - bay * h) - r


def cov(sd, fp):
    """Coverage of a pixel by a shape, from its signed distance (mm) and the pixel footprint (mm)."""
    return np.clip(0.5 - sd / fp, 0.0, 1.0).astype(np.float32)


def over(dst, colour, a):
    dst *= (1.0 - a)[..., None]
    dst += np.asarray(colour, dtype=np.float32) * a[..., None]


def smooth_noise(shape, sigma, rng, amp):
    n = rng.standard_normal(shape).astype(np.float32)
    n = cv2.GaussianBlur(n, (0, 0), sigma)
    n /= (n.std() + 1e-9)
    return 1.0 + amp * n


def make_tag(tag_id):
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    img = cv2.aruco.generateImageMarker(d, tag_id, 384).astype(np.float32) / 255.0
    return cv2.GaussianBlur(img, (0, 0), 1.2)


class Scene:
    """Camera and geometry for one image scale, with the frame renderer."""

    def __init__(self, scale: float = 1.0):
        self.scale = k = float(scale)
        self.W, self.H = int(round(REF_W * k)), int(round(REF_H * k))
        self.F, self.CX, self.CY = REF_F * k, REF_CX * k, REF_CY * k
        r_plane = rot(math.radians(6.0), math.radians(-4.0), math.radians(-1.5))
        self.E1, self.E2, self.NRM = r_plane[:, 0], r_plane[:, 1], r_plane[:, 2]
        self.P_S, self.P_A0 = self._solve_geometry()
        self.U_DIR = math.cos(ALPHA) * self.E1 + math.sin(ALPHA) * self.E2     # 3D travel direction
        self._static = None

    # ------------------------------------------------------------------ camera
    def pixel_ray(self, u, v):
        dx, dy = u - self.CX, v - self.CY
        r = np.hypot(dx, dy)
        th = r / self.F
        s = np.where(r > 1e-9, np.sin(th) / np.maximum(r, 1e-9), 1.0 / self.F)
        return np.stack([s * dx, s * dy, np.cos(th)], -1)

    def project(self, X):
        X = np.asarray(X, dtype=np.float64)
        rxy = np.hypot(X[..., 0], X[..., 1])
        th = np.arctan2(rxy, X[..., 2])
        k = np.where(rxy > 1e-12, self.F * th / np.maximum(rxy, 1e-12), self.F / X[..., 2])
        return np.stack([self.CX + k * X[..., 0], self.CY + k * X[..., 1]], -1)

    def _solve_geometry(self):
        k = self.scale
        ray_s = self.pixel_ray(np.float64(1635.0 * k), np.float64(830.0 * k))
        t = 173.0 / ray_s[2]
        for _ in range(20):
            p = ray_s * t
            a = self.project(p - self.E1 * STRIPE_LEN / 2)
            b = self.project(p + self.E1 * STRIPE_LEN / 2)
            t *= np.hypot(*(b - a)) / (820.0 * k)
        p_s = ray_s * t
        ray_a = self.pixel_ray(np.float64(665.0 * k), np.float64(375.0 * k))
        ta = (self.NRM @ p_s + DEPTH_GAP) / (self.NRM @ ray_a)
        return p_s, ray_a * ta

    # ------------------------------------------------------------------ scene points
    def arm_local_to_world(self, lx, ly, s):
        """Arm coordinates (mm) to a 3D point, for arm travel s (mm)."""
        cb, sb = math.cos(BETA), math.sin(BETA)
        px = cb * lx - sb * ly
        py = sb * lx + cb * ly
        return self.P_A0 + s * self.U_DIR + px * self.E1 + py * self.E2

    def stripe_plane_to_world(self, x, y):
        return self.P_S + x * self.E1 + y * self.E2

    def tag_corners(self, s, shake=(0.0, 0.0)):
        """True image corners (top-left, top-right, bottom-right, bottom-left) of the fixed and moving markers."""
        h = TAG_SIDE / 2
        loc = [(-h, -h), (h, -h), (h, h), (-h, h)]
        fixed = np.array([self.project(self.stripe_plane_to_world(TAG_F[0] + x, TAG_F[1] + y)) for x, y in loc])
        moving = np.array([self.project(self.arm_local_to_world(TAG_M[0] + x, TAG_M[1] + y, s)) for x, y in loc])
        sh = np.asarray(shake, dtype=np.float64)
        return fixed + sh, moving + sh

    def stripe_outline(self):
        pts = [(-STRIPE_LEN / 2, -STRIPE_HALF_H), (STRIPE_LEN / 2, -STRIPE_HALF_H),
               (STRIPE_LEN / 2, STRIPE_HALF_H), (-STRIPE_LEN / 2, STRIPE_HALF_H)]
        return np.array([self.project(self.stripe_plane_to_world(x, y)) for x, y in pts])

    def patch_outline(self, s):
        pts = [(-PATCH_HALF[0], -PATCH_HALF[1]), (PATCH_HALF[0], -PATCH_HALF[1]),
               (PATCH_HALF[0], PATCH_HALF[1]), (-PATCH_HALF[0], PATCH_HALF[1])]
        return np.array([self.project(self.arm_local_to_world(x, y, s)) for x, y in pts])

    def geometry_report(self):
        rep = {}
        a = self.project(self.stripe_plane_to_world(-STRIPE_LEN / 2, 0))
        b = self.project(self.stripe_plane_to_world(STRIPE_LEN / 2, 0))
        rep['stripe_px_len'] = float(np.hypot(*(b - a)))
        rep['stripe_ends_px'] = [a.tolist(), b.tolist()]
        for s in (0.0, 20.0, 40.0):
            o = self.patch_outline(s)
            rep['patch_s%d' % s] = dict(centre=self.project(self.arm_local_to_world(0, 0, s)).tolist(), outline=o.tolist())
        rep['depth_ratio_along_axis'] = float(self.P_A0[2] / self.P_S[2])
        rep['range_ratio'] = float(np.linalg.norm(self.P_A0) / np.linalg.norm(self.P_S))
        rep['camera'] = dict(W=self.W, H=self.H, F=self.F, CX=self.CX, CY=self.CY, model='equidistant fisheye')
        rep['stripe_length_mm'] = STRIPE_LEN
        rep['patch_width_mm'] = 2 * PATCH_HALF[0]
        rep['tag_side_mm'] = TAG_SIDE
        rep['depth_gap_mm'] = DEPTH_GAP
        return rep

    # ------------------------------------------------------------------ static layer
    def _plane_maps(self, p0):
        u, v = np.meshgrid(np.arange(self.W, dtype=np.float64), np.arange(self.H, dtype=np.float64))
        rays = self.pixel_ray(u, v)
        t = (self.NRM @ p0) / (rays @ self.NRM)
        d = rays * t[..., None] - p0
        x = d @ self.E1
        y = d @ self.E2
        gxx, gxy = np.gradient(x, axis=1), np.gradient(x, axis=0)
        gyx, gyy = np.gradient(y, axis=1), np.gradient(y, axis=0)
        fp = np.sqrt(np.abs(gxx * gyy - gxy * gyx))
        return x.astype(np.float32), y.astype(np.float32), fp.astype(np.float32)

    def _rope_xy(self, s_touch):
        """Stripe-plane position of the image point where the patch's leading edge sits at travel s_touch."""
        p = self.project(self.arm_local_to_world(PATCH_HALF[0], 0.0, s_touch))
        ray = self.pixel_ray(np.float64(p[0]), np.float64(p[1]))
        t = (self.NRM @ self.P_S) / (ray @ self.NRM)
        d = ray * t - self.P_S
        return float(d @ self.E1), float(d @ self.E2)

    def build_static(self):
        if self._static is not None:
            return self._static
        k = self.scale
        H, W = self.H, self.W
        rng = np.random.default_rng(7)
        xs, ys, fp = self._plane_maps(self.P_S)
        img = np.empty((H, W, 3), np.float32)
        # deck with non-skid texture
        tex = 1.0 + 0.05 * np.sin(2 * np.pi * xs / 2.3) * np.sin(2 * np.pi * ys / 2.3)
        tex *= smooth_noise((H, W), 60 * k, rng, 0.03)
        img[:] = lin((203, 203, 197))
        img *= tex[..., None]
        # mast and collar: shiny grey, left side
        a = cov(xs + 118.0, fp)
        shade = 0.55 + 0.45 * np.clip((ys + 80) / 160.0, 0, 1) + 0.25 * np.exp(-((xs + 150) / 18.0) ** 2)
        over(img, lin((175, 178, 182)), a)
        img *= (1 + a * (shade.astype(np.float32) - 1))[..., None]
        # translucent blue-green clutter, lower left
        a = cov(sd_box(xs, ys, -92, 26, 20, 18), fp)
        over(img, lin((150, 200, 205)) * 1.0, a * smooth_noise((H, W), 9 * k, rng, 0.25).clip(0.3, 1.0))
        # a thin green cord in the background (same hue family as the patch)
        a = cov(sd_capsule(xs, ys, -70, 41, -18, 36, 1.3), fp)
        over(img, lin((95, 170, 70)), a)
        # deck bolts
        for bx, by in [(-62, 16), (-62, 28), (-4, 31), (63, 27), (-88, -8)]:
            over(img, lin((60, 60, 62)), cov(sd_circle(xs, ys, bx, by, 4.6), fp))
            over(img, lin((176, 176, 180)), cov(sd_circle(xs, ys, bx, by, 3.6), fp))
        # block that carries the stripe
        over(img, lin((42, 44, 47)), cov(sd_box(xs, ys, 0, 4, 50, 18), fp))
        # orange stripe: hand-cut tape, right end slanted about 3.4 degrees, nominal 87 mm at mid height
        sd = np.maximum(np.maximum(-(xs + STRIPE_LEN / 2), (xs - STRIPE_LEN / 2 + 0.06 * ys) / math.hypot(1, 0.06)),
                        np.abs(ys) - STRIPE_HALF_H)
        a = cov(sd, fp)
        stripe_tex = smooth_noise((H, W), 25 * k, rng, 0.05)
        smudge = 1 - 0.18 * np.exp(-(((xs + 12) / 3.0) ** 2 + ((ys + 2) / 2.2) ** 2)) \
                   - 0.12 * np.exp(-(((xs - 21) / 1.5) ** 2 + ((ys - 3) / 4.0) ** 2))
        over(img, lin((226, 86, 26)), a)
        img *= (1 + a * (stripe_tex * smudge.astype(np.float32) - 1))[..., None]
        # fixed marker
        tag = make_tag(FIXED_ID)
        a = cov(sd_box(xs, ys, TAG_F[0], TAG_F[1], TAG_SIDE / 2 + 3, TAG_SIDE / 2 + 3), fp)
        over(img, lin((238, 238, 236)), a)
        mx = ((xs - (TAG_F[0] - TAG_SIDE / 2)) / TAG_SIDE * 384 - 0.5).astype(np.float32)
        my = ((ys - (TAG_F[1] - TAG_SIDE / 2)) / TAG_SIDE * 384 - 0.5).astype(np.float32)
        b = cv2.remap(tag, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        a = cov(sd_box(xs, ys, TAG_F[0], TAG_F[1], TAG_SIDE / 2, TAG_SIDE / 2), fp)
        tagcol = lin((22, 22, 24))[None, None, :] * (1 - b[..., None]) + lin((238, 238, 236))[None, None, :] * b[..., None]
        img *= (1 - a)[..., None]
        img += tagcol * a[..., None]
        # thin red control line, upper right (same hue family as the stripe)
        a = cov(sd_capsule(xs, ys, 10, -62, 140, -56, 1.4), fp)
        over(img, lin((205, 48, 40)), a)
        # dark rope in front of the arm
        rx, ry = self._rope_xy(ROPE_AT_MM)
        rope_a = cov(sd_capsule(xs, ys, rx + 1.5 - 6.0, ry - 60.0, rx + 1.5 + 6.0, ry + 60.0, 1.5), fp)
        # arm plane maps, restricted to the band of rows the arm can occupy
        xa, ya, fpa = self._plane_maps(self.P_A0)
        rows = []
        for s in (0.0, 40.0):
            for lx in (-75.0, 60.0):
                for ly in (-18.0, 18.0):
                    rows.append(self.project(self.arm_local_to_world(lx, ly, s))[1])
        r0 = max(0, int(min(rows)) - 12)
        r1 = min(H, int(max(rows)) + 12)
        sr0, sr1 = int(640 * k), int(1010 * k)
        self._static = dict(
            sr0=sr0, sr1=sr1, xs=xs[sr0:sr1], ys=ys[sr0:sr1], fps=fp[sr0:sr1],
            img=img, rope_a=rope_a, r0=r0, r1=r1, xa=xa[r0:r1], ya=ya[r0:r1], fpa=fpa[r0:r1],
            tag_m=make_tag(MOVING_ID), patch_tex=smooth_noise((512, 512), 30, rng, 0.05),
            uu=np.arange(W, dtype=np.float32)[None, :], vv=np.arange(H, dtype=np.float32)[:, None])
        return self._static

    # ------------------------------------------------------------------ one frame
    def render(self, i, meta):
        """Render frame i of a schedule.  Returns an 8-bit RGB image."""
        S = self.build_static()
        k = self.scale
        rng = np.random.default_rng(1000 + i)
        img = S['img'].copy()
        r0, r1 = S['r0'], S['r1']
        s = meta['s']
        ux, uy = math.cos(ALPHA), math.sin(ALPHA)
        cb, sb = math.cos(BETA), math.sin(BETA)
        lx0 = S['xa'] - s * ux
        ly0 = S['ya'] - s * uy
        lx = cb * lx0 + sb * ly0
        ly = -sb * lx0 + cb * ly0
        fpa = S['fpa']
        band = img[r0:r1]
        # arm body
        a_arm = cov(sd_box(lx, ly, -7.5, 0, 67.5, 18), fpa)
        over(band, lin((46, 48, 51)), a_arm)
        for bx in (-68.0, 50.0):
            over(band, lin((70, 70, 72)), cov(sd_circle(lx, ly, bx, 0, 6.0), fpa))
            over(band, lin((182, 182, 186)), cov(sd_circle(lx, ly, bx, 0, 4.6), fpa))
        # green patch
        a_p = cov(sd_box(lx, ly, 0, 0, PATCH_HALF[0], PATCH_HALF[1]), fpa)
        ptex = cv2.remap(S['patch_tex'], (lx + 20) * 12.0, (ly + 20) * 12.0, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        over(band, lin((122, 216, 62)), a_p)
        band *= (1 + a_p * (ptex - 1))[..., None]
        if meta['droplets']:
            for dx, dy, dr in DROPLETS:
                a = cov(sd_circle(lx, ly, dx, dy, dr), fpa)
                band *= (1 - 0.45 * a)[..., None]
                over(band, (1.6, 1.6, 1.6), 0.9 * cov(sd_circle(lx, ly, dx - 0.3 * dr, dy - 0.3 * dr, 0.4 * dr), fpa))
        # moving marker
        a = cov(sd_box(lx, ly, TAG_M[0], TAG_M[1], TAG_SIDE / 2 + 3, TAG_SIDE / 2 + 3), fpa)
        over(band, lin((238, 238, 236)), a)
        mx = (lx - (TAG_M[0] - TAG_SIDE / 2)) / TAG_SIDE * 384 - 0.5
        my = (ly - (TAG_M[1] - TAG_SIDE / 2)) / TAG_SIDE * 384 - 0.5
        b = cv2.remap(S['tag_m'], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        a = cov(sd_box(lx, ly, TAG_M[0], TAG_M[1], TAG_SIDE / 2, TAG_SIDE / 2), fpa)
        tagcol = lin((22, 22, 24))[None, None, :] * (1 - b[..., None]) + lin((238, 238, 236))[None, None, :] * b[..., None]
        band *= (1 - a)[..., None]
        band += tagcol * a[..., None]
        if meta['droplets']:
            for dx, dy, dr in TAG_DROPLETS:
                a = cov(sd_circle(lx, ly, dx, dy, dr), fpa)
                band *= (1 - 0.45 * a)[..., None]
                over(band, (1.6, 1.6, 1.6), 0.9 * cov(sd_circle(lx, ly, dx - 0.3 * dr, dy - 0.3 * dr, 0.4 * dr), fpa))
            sb_ = img[S['sr0']:S['sr1']]
            for dx, dy, dr in STRIPE_DROPLETS:
                a = cov(sd_circle(S['xs'], S['ys'], dx, dy, dr), S['fps'])
                sb_ *= (1 - 0.45 * a)[..., None]
                over(sb_, (1.6, 1.6, 1.6), 0.9 * cov(sd_circle(S['xs'], S['ys'], dx - 0.3 * dr, dy - 0.3 * dr, 0.4 * dr), S['fps']))
        # rope in front
        over(img, lin((30, 30, 34)), S['rope_a'])
        # passing object (hand, shoe, flicking line) in pixel space
        uu, vv = S['uu'], S['vv']
        if meta['occ'] is not None:
            ou, ov, orx, ory, oang, ocol = meta['occ']
            ca, sa = math.cos(oang), math.sin(oang)
            du, dv = uu - ou, vv - ov
            e = np.sqrt(((ca * du + sa * dv) / orx) ** 2 + ((-sa * du + ca * dv) / ory) ** 2)
            over(img, lin(ocol), np.clip((1.0 - e) * 12.0, 0, 1).astype(np.float32))
        # lighting: exposure, white balance, soft-edged shadow, glare
        gain = np.array([meta['gain'] * (1 + meta['wb']), meta['gain'], meta['gain'] * (1 - meta['wb'])], np.float32)
        if meta['shadow'] is not None:
            ang, off, depth = meta['shadow']
            d = (math.cos(ang) * uu + math.sin(ang) * vv - off) / (30.0 * k)
            m = 1.0 / (1.0 + np.exp(-d))
            img *= (1 - (1 - depth) * m)[..., None] * np.array([0.90, 1.0, 1.14], np.float32) ** m[..., None]
        img *= gain
        if meta['glare'] is not None:
            gu, gv, gs, ga = meta['glare']
            g = ga * np.exp(-((uu - gu) ** 2 + (vv - gv) ** 2) / (2 * gs * gs))
            img += g[..., None]
        img = cv2.GaussianBlur(img, (0, 0), 1.1)
        np.clip(img, 0, 1, out=img)
        img **= (1.0 / GAMMA)
        img += rng.normal(0, 0.011, img.shape).astype(np.float32)
        dx, dy = meta['shake']
        img = cv2.warpAffine(img, np.float32([[1, 0, dx], [0, 1, dy]]), (self.W, self.H), flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_REPLICATE)
        return np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)

    # ------------------------------------------------------------------ helpers for schedules
    def _targets(self, s):
        """Centre and half extent, in pixels, of the four things glare and passing objects aim at."""
        k = self.scale
        return [(1635.0 * k, 830.0 * k, 380.0 * k, 60.0 * k),
                tuple(self.project(self.arm_local_to_world(0, 0, s))) + (150.0 * k, 80.0 * k),
                tuple(self.project(self.arm_local_to_world(TAG_M[0], TAG_M[1], s))) + (120.0 * k, 110.0 * k),
                tuple(self.project(self.stripe_plane_to_world(TAG_F[0], TAG_F[1]))) + (120.0 * k, 110.0 * k)]


def _stamp(i, interval_s, start=(16, 19, 31)):
    """EXIF date and sub-second strings for frame i."""
    t = start[0] * 3600 + start[1] * 60 + start[2] + i * interval_s
    sec = int(math.floor(t + 1e-9))
    sub = int(round((t - sec) * 1000))
    return "2022:04:06 %02d:%02d:%02d" % (sec // 3600, (sec % 3600) // 60, sec % 60), "%03d" % sub


def bench_schedule(scene: Scene, n: int, seed: int = 3):
    """The long benchmark session: 16 holds, ramps, drifting exposure, shadows, drops, glare, passing objects."""
    k = scene.scale
    rng = np.random.default_rng(seed)
    key = [(0, 22.0), (0.030, 22.0), (0.032, 22.5), (0.075, 22.5), (0.078, 12.0), (0.125, 12.0), (0.126, 12.3),
           (0.160, 12.3), (0.163, 2.0), (0.185, 2.0), (0.385, 38.0), (0.440, 38.0), (0.443, 30.0), (0.500, 30.0),
           (0.502, 35.5), (0.560, 35.5), (0.563, 8.0), (0.620, 8.0), (0.621, 8.2), (0.680, 8.2), (0.683, 25.0),
           (0.740, 25.0), (0.741, 25.1), (0.790, 25.1), (0.793, 1.0), (0.850, 1.0), (0.853, 39.0), (0.905, 39.0),
           (0.908, 17.0), (0.950, 17.0), (0.951, 17.5), (1.0, 17.5)]
    kt = np.array([q[0] for q in key]) * (n - 1)
    kv = np.array([q[1] for q in key])
    s = np.interp(np.arange(n), kt, kv) + rng.normal(0, 0.03, n)
    # exposure: slow drift plus frame-to-frame hunting, and a few badly exposed frames
    t = np.arange(n)
    gain = 0.95 + 0.28 * np.sin(2 * np.pi * t / (n / 3.3) + 0.7) + 0.10 * np.sin(2 * np.pi * t / 97.0)
    ar = np.zeros(n)
    for j in range(1, n):
        ar[j] = 0.97 * ar[j - 1] + rng.normal(0, 0.02)
    gain = np.clip(gain + ar, 0.5, 1.45)
    bad = rng.random(n) < 0.004
    gain[bad] = rng.choice([0.28, 1.9], bad.sum())
    wb = 0.05 * np.sin(2 * np.pi * t / (n / 2.1)) + rng.normal(0, 0.006, n)
    metas = []
    shadow_spans = [(0.10, 0.22), (0.46, 0.55), (0.80, 0.90)]
    drop_span = (0.33, 0.43)
    drift = np.cumsum(rng.normal(0, 0.05, (n, 2)), axis=0)
    drift -= np.linspace(0, 1, n)[:, None] * drift[-1]
    for i in range(n):
        f = i / (n - 1)
        shadow = None
        for a, b in shadow_spans:
            if a <= f <= b:
                ph = (f - a) / (b - a)
                shadow = (0.35 + 0.5 * math.sin(6.3 * ph), (300.0 + 1900.0 * ph + 60 * math.sin(40 * ph)) * k, 0.40)
        tgt = scene._targets(s[i])
        glare = None
        if rng.random() < 0.07:
            cu, cv_, hu, hv = tgt[rng.integers(0, 4)]
            glare = (float(cu + rng.uniform(-hu, hu)), float(cv_ + rng.uniform(-hv, hv)),
                     rng.uniform(35, 85) * k, rng.uniform(0.8, 2.2))
        occ = None
        if rng.random() < 0.024:
            col = [(205, 150, 120), (35, 35, 40), (190, 60, 45)][rng.integers(0, 3)]
            cu, cv_, hu, hv = tgt[rng.integers(0, 4)]
            occ = (float(cu + rng.uniform(-1.2 * hu, 1.2 * hu)), float(cv_ + rng.uniform(-1.5 * hv, 1.5 * hv)),
                   rng.uniform(60, 180) * k, rng.uniform(50, 120) * k, rng.uniform(0, 3.14), col)
        ts, sub = _stamp(i, 1.0)
        metas.append(dict(file="G003%04d.JPG" % (1001 + i), ts=ts, subsec=sub, s=float(s[i]), gain=float(gain[i]),
                          wb=float(wb[i]), shadow=shadow, glare=glare, occ=occ,
                          droplets=bool(drop_span[0] <= f <= drop_span[1]),
                          shake=(float((drift[i, 0] + rng.normal(0, 1.0)) * k), float((drift[i, 1] + rng.normal(0, 1.0)) * k))))
    return metas


DOCK_POSITIONS = (2.0, 11.0, 20.0, 29.0, 38.0)


def dock_schedule(scene: Scene, interval_s: float = 1.0, hold_s: float = 12.0, move_s: float = 4.0,
                  positions=DOCK_POSITIONS, seed: int = 11):
    """A dock test: each known position held in turn, out and back, in ordinary light.

    Returns the frame list and the list of held positions in the order they occur.
    """
    k = scene.scale
    rng = np.random.default_rng(seed)
    holds = list(positions) + list(positions[-2::-1])
    nh = max(int(round(hold_s / interval_s)), 2)
    nm = max(int(round(move_s / interval_s)), 1)
    s = []
    for j, p in enumerate(holds):
        s += [p] * nh
        if j + 1 < len(holds):
            s += list(np.linspace(p, holds[j + 1], nm + 2)[1:-1])
    n = len(s)
    s = np.array(s) + rng.normal(0, 0.02, n)
    t = np.arange(n)
    gain = np.clip(0.98 + 0.18 * np.sin(2 * np.pi * t / (n / 1.7) + 0.4) + rng.normal(0, 0.015, n), 0.6, 1.3)
    wb = 0.03 * np.sin(2 * np.pi * t / (n / 1.3)) + rng.normal(0, 0.004, n)
    drift = np.cumsum(rng.normal(0, 0.04, (n, 2)), axis=0)
    metas = []
    for i in range(n):
        f = i / max(n - 1, 1)
        shadow = None
        if 0.36 <= f <= 0.52:                         # one shadow crossing the picture
            ph = (f - 0.36) / 0.16
            shadow = (0.45, (300.0 + 1900.0 * ph) * k, 0.45)
        tgt = scene._targets(s[i])
        glare = None
        if rng.random() < 0.04:
            cu, cv_, hu, hv = tgt[rng.integers(0, 4)]
            glare = (float(cu + rng.uniform(-hu, hu)), float(cv_ + rng.uniform(-hv, hv)),
                     rng.uniform(35, 85) * k, rng.uniform(0.8, 2.0))
        occ = None
        if rng.random() < 0.02:
            col = [(205, 150, 120), (35, 35, 40), (190, 60, 45)][rng.integers(0, 3)]
            cu, cv_, hu, hv = tgt[rng.integers(0, 4)]
            occ = (float(cu + rng.uniform(-1.2 * hu, 1.2 * hu)), float(cv_ + rng.uniform(-1.5 * hv, 1.5 * hv)),
                   rng.uniform(60, 180) * k, rng.uniform(50, 120) * k, rng.uniform(0, 3.14), col)
        ts, sub = _stamp(i, interval_s)
        metas.append(dict(file="G001%04d.JPG" % (1 + i), ts=ts, subsec=sub, s=float(s[i]), gain=float(gain[i]),
                          wb=float(wb[i]), shadow=shadow, glare=glare, occ=occ, droplets=False,
                          shake=(float((drift[i, 0] + rng.normal(0, 0.7)) * k), float((drift[i, 1] + rng.normal(0, 0.7)) * k))))
    return metas, holds


def parked_schedule(scene: Scene, n: int = 60, seed: int = 5):
    """A mast that hardly moves: 20 mm with one 0.4 mm step half way.  Tests the no-travel fallbacks."""
    k = scene.scale
    rng = np.random.default_rng(seed)
    s = 20.0 + 0.4 * (np.arange(n) >= n // 2) + rng.normal(0, 0.02, n)
    metas = []
    for i in range(n):
        ts, sub = _stamp(i, 1.0)
        metas.append(dict(file="G002%04d.JPG" % (1 + i), ts=ts, subsec=sub, s=float(s[i]),
                          gain=float(1.0 + 0.05 * math.sin(i / 9.0)), wb=0.0, shadow=None, glare=None, occ=None,
                          droplets=False, shake=(float(rng.normal(0, 0.7) * k), float(rng.normal(0, 0.7) * k))))
    return metas


# ---------------------------------------------------------------------- writing a session
_SCENES: dict = {}


def _scene(scale):
    if scale not in _SCENES:
        _SCENES[scale] = Scene(scale)
    return _SCENES[scale]


def save_frame(rgb, path, ts, subsec=None, quality=92):
    exif = Image.Exif()
    exif[0x010F] = "SYNTH"                                   # Make
    ifd = exif.get_ifd(ExifTags.IFD.Exif)
    ifd[0x9003] = ts                                         # DateTimeOriginal
    if subsec is not None and subsec != "000":
        ifd[0x9291] = subsec                                 # SubSecTimeOriginal
    Image.fromarray(rgb).save(path, quality=quality, exif=exif)


def _render_job(job):
    scale, i, meta, outdir = job
    scene = _scene(scale)
    save_frame(scene.render(i, meta), os.path.join(outdir, meta['file']), meta['ts'], meta.get('subsec'))
    return i


def session_config_text(scene: Scene, metas, holds=None, method="both", sample_index=0, frames_glob="frames/*.JPG",
                        out_dir="out"):
    """A ready-to-run config for a synthetic session, with boxes worked out from the scene geometry."""
    s0 = metas[sample_index]['s']
    so = scene.stripe_outline()
    po = scene.patch_outline(s0)
    travel = np.concatenate([scene.patch_outline(0.0), scene.patch_outline(40.0), so])
    m = 60.0 * scene.scale

    def box(pts, pad):
        return [int(round(pts[:, 0].min() - pad)), int(round(pts[:, 1].min() - pad)),
                int(round(pts[:, 0].max() + pad)), int(round(pts[:, 1].max() + pad))]

    search = box(travel, 2 * m)
    search = [max(search[0], 0), max(search[1], 0), min(search[2], scene.W), min(search[3], scene.H)]
    lines = ['# Synthetic session written by "vsp synth".  The true travel of every frame is in truth.json.',
             '', '[input]', 'frames = "%s"' % frames_glob, '', '[output]', 'dir = "%s"' % out_dir, 'overlays = 6', '']
    if method in ("markers", "both"):
        lines += ['[markers]', 'dictionary = "4x4_50"', 'fixed_id = %d' % FIXED_ID, 'moving_id = %d' % MOVING_ID,
                  'size_mm = %.1f' % TAG_SIDE, '']
    if method in ("tape", "both"):
        lines += ['[tape]', 'sample_frame = %d' % (sample_index + 1), 'stripe_box = %s' % box(so, 0.15 * m),
                  'patch_box = %s' % box(po, 0.15 * m), 'search = %s' % search,
                  'patch_width_mm = %.1f' % (2 * PATCH_HALF[0]), 'stripe_length_mm = %.1f' % STRIPE_LEN, '']
    if holds:
        lines += ['[calibration]', 'holds_mm = [%s]' % ', '.join('%.1f' % h for h in holds), '']
    return '\n'.join(lines)


def write_session(outdir, schedule="dock", scale=0.5, n=None, method="both", processes=None, interval_s=1.0,
                  only=None, progress=None):
    """Render a synthetic session into outdir/frames and write truth.json and config.toml beside it."""
    if schedule not in SCHEDULES:
        raise ValueError("schedule must be one of %s" % ", ".join(SCHEDULES))
    scene = _scene(float(scale))
    holds = None
    if schedule == "dock":
        metas, holds = dock_schedule(scene, interval_s=interval_s)
    elif schedule == "bench":
        metas = bench_schedule(scene, int(n or 5306))
    else:
        metas = parked_schedule(scene, int(n or 60))
    frames_dir = os.path.join(outdir, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    truth = dict(schedule=schedule, scale=float(scale), holds_mm=holds, geometry=scene.geometry_report(), frames=metas)
    with open(os.path.join(outdir, "truth.json"), "w") as fh:
        json.dump(truth, fh)
    with open(os.path.join(outdir, "config.toml"), "w") as fh:
        fh.write(session_config_text(scene, metas, holds=holds, method=method))
    jobs = [(float(scale), i, m, frames_dir) for i, m in enumerate(metas) if only is None or i in only]
    processes = processes or min(os.cpu_count() or 1, 8)
    if processes <= 1 or len(jobs) < 8:
        for k, job in enumerate(jobs):
            _render_job(job)
            if progress:
                progress(k + 1, len(jobs))
    else:
        # fresh worker processes ("spawn"), never a fork: a forked copy of a program that has already
        # used OpenCV's threads can hang, and this function is also called from inside the test suite
        with multiprocessing.get_context("spawn").Pool(min(processes, len(jobs))) as pool:
            for k, _ in enumerate(pool.imap_unordered(_render_job, jobs, chunksize=4)):
                if progress:
                    progress(k + 1, len(jobs))
    return dict(frames_dir=frames_dir, truth=os.path.join(outdir, "truth.json"),
                config=os.path.join(outdir, "config.toml"), n=len(jobs), holds_mm=holds)
