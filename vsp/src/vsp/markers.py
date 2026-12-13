"""Printed square markers: find them by ID, then measure their corners properly.

OpenCV finds the markers and reads their IDs.  The corners it reports are good
to about a pixel, and they sit slightly inside the true corners, because a
blurred black-to-white edge in a normal (gamma-encoded) picture looks shifted
towards the dark side.  Measured on the synthetic frames, that makes a marker
look 0.7 to 0.9 percent smaller than it is, which becomes a scale error of the
same size when the marker is used as a ruler.

So the corners are measured again here: the picture is converted back to linear
light, each side of the black square is located at many points along its
length to a fraction of a pixel, a straight line is fitted to each side, and
the corners are taken where the lines cross.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

DICTIONARIES = {
    "4x4_50": "DICT_4X4_50", "4x4_100": "DICT_4X4_100", "4x4_250": "DICT_4X4_250",
    "5x5_50": "DICT_5X5_50", "5x5_100": "DICT_5X5_100", "5x5_250": "DICT_5X5_250",
    "6x6_50": "DICT_6X6_50", "6x6_100": "DICT_6X6_100", "6x6_250": "DICT_6X6_250",
    "apriltag_36h11": "DICT_APRILTAG_36h11",
}
# number of cells across a marker, black border included
CELLS = {"4x4": 6, "5x5": 7, "6x6": 8, "apriltag_36h11": 8}


def get_dictionary(name: str):
    key = name.lower()
    if key not in DICTIONARIES:
        raise ValueError("unknown marker dictionary %r (choose from %s)" % (name, ", ".join(sorted(DICTIONARIES))))
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICTIONARIES[key]))


def cells_across(name: str) -> int:
    key = name.lower()
    for prefix, n in CELLS.items():
        if key.startswith(prefix):
            return n
    return 6


def linear_lut(gamma: float) -> np.ndarray:
    """8-bit code value to linear light."""
    return ((np.arange(256, dtype=np.float64) / 255.0) ** float(gamma)).astype(np.float32)


@dataclass
class MarkerObs:
    corners: np.ndarray        # (4, 2) refined corners: top-left, top-right, bottom-right, bottom-left of the marker
    raw: np.ndarray            # (4, 2) corners as OpenCV reported them
    rms: float                 # scatter of the side points about their fitted lines, pixels
    white: float               # level of the white paper next to the marker, 0 to 255
    refined: bool              # False when the sides could not be measured and raw corners are returned


def refine_quad(gray: np.ndarray, quad: np.ndarray, lut: np.ndarray, cells: int = 6):
    """Measure the four sides of a dark square on a light ground and return the corners where they cross.

    gray is the 8-bit picture, quad the approximate corners in order around the square.
    Returns (corners, rms, white) or None when a side cannot be measured.
    """
    c = np.asarray(quad, dtype=np.float64)
    side = float(np.mean([np.linalg.norm(c[(k + 1) % 4] - c[k]) for k in range(4)]))
    if not np.isfinite(side) or side < 12:
        return None
    cell = side / cells
    half = int(np.clip(round(0.4 * cell), 3, 10))            # how far each side of an edge the profile reaches
    nsamp = int(np.clip(round(0.6 * side), 12, 48))
    plateau = 3 if half >= 5 else 2
    cen = c.mean(0)
    x0 = int(max(np.floor(c[:, 0].min()) - half - 3, 0))
    y0 = int(max(np.floor(c[:, 1].min()) - half - 3, 0))
    x1 = int(min(np.ceil(c[:, 0].max()) + half + 4, gray.shape[1]))
    y1 = int(min(np.ceil(c[:, 1].max()) + half + 4, gray.shape[0]))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    lin = lut[gray[y0:y1, x0:x1]]
    off = np.array([x0, y0], dtype=np.float64)
    t = np.arange(-half, half + 1, dtype=np.float64)
    fr = np.linspace(0.12, 0.88, nsamp)
    lines, sq, npts, whites = [], 0.0, 0, []
    for k in range(4):
        a, b = c[k], c[(k + 1) % 4]
        d = b - a
        nrm = np.array([-d[1], d[0]]) / np.hypot(d[0], d[1])
        if nrm @ (cen - a) > 0:
            nrm = -nrm                                        # pointing out of the square
        base = a[None, :] + fr[:, None] * d[None, :]
        px = base[:, None, :] + t[None, :, None] * nrm[None, None, :] - off
        prof = cv2.remap(lin, px[..., 0].astype(np.float32), px[..., 1].astype(np.float32), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
        lo = np.median(prof[:, :plateau], axis=1)             # inside the square: dark
        hi = np.median(prof[:, -plateau:], axis=1)            # outside: paper
        hv = 0.5 * (lo + hi)
        pts = []
        for j in range(nsamp):
            if hi[j] - lo[j] < 0.02 or hi[j] < 2.0 * lo[j]:
                continue
            p = prof[j]
            idx = np.nonzero((p[:-1] < hv[j]) & (p[1:] >= hv[j]))[0]
            if idx.size == 0:
                continue
            i = idx[np.argmin(np.abs(idx + 0.5 - half))]
            pts.append(base[j] + (t[i] + (hv[j] - p[i]) / (p[i + 1] - p[i])) * nrm)
            whites.append(hi[j])
        if len(pts) < max(6, nsamp // 3):
            return None
        pts = np.asarray(pts)
        keep = np.ones(len(pts), bool)
        for _ in range(3):                                    # straight line through the points, outliers trimmed
            m = pts[keep].mean(0)
            _, _, vt = np.linalg.svd(pts[keep] - m)
            dirv = vt[0]
            r = (pts - m) @ np.array([-dirv[1], dirv[0]])
            sig = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep]))) + 0.02
            keep = np.abs(r) < 3 * sig
            if keep.sum() < 4:
                return None
        lines.append((m, dirv))
        sq += float(np.sum(r[keep] ** 2))
        npts += int(keep.sum())
    out = np.empty((4, 2))
    for k in range(4):
        m1, d1 = lines[(k - 1) % 4]
        m2, d2 = lines[k]
        mat = np.array([d1, -d2]).T
        if abs(np.linalg.det(mat)) < 1e-6:
            return None
        out[k] = m1 + np.linalg.solve(mat, m2 - m1)[0] * d1
    if np.max(np.linalg.norm(out - c, axis=1)) > max(3.0, 0.08 * side):
        return None
    white = 255.0 * float(np.median(whites)) ** (1.0 / _gamma_of(lut))
    return out, float(np.sqrt(sq / max(npts, 1))), white


def _gamma_of(lut: np.ndarray) -> float:
    """Recover the exponent a lookup table was built with (it is a pure power law)."""
    v = float(lut[128])
    if v <= 0:
        return 1.0
    return float(np.log(v) / np.log(128.0 / 255.0))


class MarkerFinder:
    """Finds the wanted marker IDs in a frame and returns refined corners for each."""

    def __init__(self, dictionary: str = "4x4_50", ids=(0, 1), gamma: float = 2.2, search=None, shrink: int = 1):
        self.dictionary = dictionary
        self.ids = tuple(int(i) for i in ids)
        self.cells = cells_across(dictionary)
        self.lut = linear_lut(gamma)
        self.search = None if search is None else tuple(int(v) for v in search)
        self.shrink = max(int(shrink), 1)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE
        self._detector = cv2.aruco.ArucoDetector(get_dictionary(dictionary), params)

    def _detect(self, gray, shrink):
        if shrink > 1:
            small = cv2.resize(gray, None, fx=1.0 / shrink, fy=1.0 / shrink, interpolation=cv2.INTER_AREA)
        else:
            small = gray
        corners, ids, _ = self._detector.detectMarkers(small)
        found = {}
        if ids is None:
            return found
        for quad, i in zip(corners, ids.ravel()):
            i = int(i)
            if i not in self.ids:
                continue
            q = quad.reshape(4, 2).astype(np.float64)
            if shrink > 1:
                q = (q + 0.5) * shrink - 0.5
            if i not in found or cv2.contourArea(q.astype(np.float32)) > cv2.contourArea(found[i].astype(np.float32)):
                found[i] = q
        return found

    def all_ids(self, gray):
        """Every marker ID of this dictionary visible in the frame (for messages when the wanted ones are missing)."""
        _, ids, _ = self._detector.detectMarkers(gray)
        return [] if ids is None else sorted(int(i) for i in ids.ravel())

    def find(self, gray: np.ndarray) -> dict:
        """gray: the whole frame, 8-bit.  Returns {id: MarkerObs} for the wanted IDs that were found."""
        ox = oy = 0
        view = gray
        if self.search is not None:
            x0, y0, x1, y1 = self.search
            x0, y0 = max(x0, 0), max(y0, 0)
            view = gray[y0:y1, x0:x1]
            ox, oy = x0, y0
        found = self._detect(view, self.shrink)
        if self.shrink > 1 and len(found) < len(self.ids):
            for i, q in self._detect(view, 1).items():
                found.setdefault(i, q)
        out = {}
        for i, q in found.items():
            q = q + np.array([ox, oy], dtype=np.float64)
            res = refine_quad(gray, q, self.lut, self.cells)
            if res is None:
                out[i] = MarkerObs(q, q, float("nan"), float("nan"), False)
            else:
                out[i] = MarkerObs(res[0], q, res[1], res[2], True)
        return out
