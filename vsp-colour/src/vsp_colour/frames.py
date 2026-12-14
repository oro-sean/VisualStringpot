"""Finding the photos, reading their capture times and loading them one at a time."""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from datetime import datetime, timedelta

import cv2
import numpy as np
from PIL import Image

EXIF_IFD = 0x8769
DATETIME_ORIGINAL = 36867
SUBSEC_ORIGINAL = 37521
DATETIME = 306
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


@dataclass
class Frame:
    path: str
    time: datetime
    time_source: str        # "exif" or "file"


def capture_time(path: str) -> tuple[datetime, str]:
    """Capture time from EXIF (with sub-seconds when the camera writes them), else the file's modified time."""
    try:
        with Image.open(path) as im:
            ex = im.getexif()
            sub = ex.get_ifd(EXIF_IFD)
            s = sub.get(DATETIME_ORIGINAL) or ex.get(DATETIME)
            if s:
                t = datetime.strptime(str(s).strip("\x00 "), "%Y:%m:%d %H:%M:%S")
                ss = str(sub.get(SUBSEC_ORIGINAL, "")).strip("\x00 ")
                if ss.isdigit():
                    t += timedelta(seconds=int(ss) / 10 ** len(ss))
                return t, "exif"
    except (OSError, ValueError):
        pass
    return datetime.fromtimestamp(os.path.getmtime(path)), "file"


def list_frames(pattern: str, clock_offset_s: float = 0.0) -> list[Frame]:
    """Every picture matching the pattern, sorted by capture time and then name. Other files are skipped."""
    paths = [p for p in glob.glob(pattern) if os.path.splitext(p)[1].lower() in IMAGE_EXT and os.path.isfile(p)]
    out = []
    for p in paths:
        t, src = capture_time(p)
        out.append(Frame(p, t - timedelta(seconds=clock_offset_s), src))
    out.sort(key=lambda f: (f.time, os.path.basename(f.path)))
    return out


def read_crop(path: str, region) -> np.ndarray:
    """The region of a photo as BGR uint8. Raises OSError for a file that cannot be read or is too small."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise OSError(f"cannot read {path}")
    x0, y0, x1, y1 = region
    if img.shape[0] < y1 or img.shape[1] < x1:
        raise OSError(f"{os.path.basename(path)} is {img.shape[1]}x{img.shape[0]}, smaller than region.crop")
    return img[y0:y1, x0:x1]
