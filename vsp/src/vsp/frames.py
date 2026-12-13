"""Where the frames come from: a folder of stills or a video file, read one frame at a time."""
from __future__ import annotations

import bisect
import glob
import os
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Iterator, Optional

import cv2
from PIL import Image

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")


class FrameError(ValueError):
    """The frames could not be found or opened."""


@dataclass
class Frame:
    index: int                          # position in the session, counted from 0
    name: str                           # file name, or f000123 for a video frame
    t: float                            # seconds from the first frame
    clock: Optional[datetime] = None    # camera clock time, when known
    path: Optional[str] = None          # stills
    video_index: Optional[int] = None   # video


def natural_key(name: str):
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", name)]


def exif_time(path: str):
    """Time a still was taken, from its EXIF data.  Returns (datetime, has_subseconds) or None."""
    try:
        with Image.open(path) as im:
            ex = im.getexif()
            sub = ex.get_ifd(0x8769)
            raw = sub.get(0x9003) or sub.get(0x9004) or ex.get(0x0132)
            subsec = sub.get(0x9291) or sub.get(0x9292)
    except Exception:
        return None
    if not raw:
        return None
    try:
        dt = datetime.strptime(str(raw).strip()[:19], "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None
    digits = re.sub(r"\D", "", str(subsec)) if subsec is not None else ""
    if digits:
        dt += timedelta(seconds=float("0." + digits))
    return dt, bool(digits)


def parse_clock(text: str) -> datetime:
    """A date and time typed in a config file, such as 2022-04-06 16:19:31."""
    s = str(text).strip().replace("T", " ")
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            pass
    raise FrameError("cannot read %r as a date and time; write it like 2022-04-06 16:19:31" % text)


def format_clock(dt: Optional[datetime]) -> str:
    return "" if dt is None else dt.isoformat(timespec="milliseconds")


def _thin(times, every_s):
    """Indices to keep so that kept frames are at least every_s apart."""
    if not every_s or every_s <= 0:
        return list(range(len(times)))
    keep, last = [], None
    for i, t in enumerate(times):
        if last is None or t - last >= every_s - 1e-6:
            keep.append(i)
            last = t
    return keep


class FrameSource:
    """A session's frames in order, with their times.  Use read() for one frame or images() to walk through."""

    def __init__(self, kind: str, frames: list, notes: list, video_path: Optional[str] = None, fps: float = 0.0):
        self.kind = kind
        self.frames = frames
        self.notes = notes
        self.video_path = video_path
        self.fps = fps

    def __len__(self):
        return len(self.frames)

    # ------------------------------------------------------------------ stills
    @classmethod
    def from_stills(cls, pattern: str, every_s: float = 0.0, interval_s: Optional[float] = None,
                    clock_offset_s: float = 0.0) -> "FrameSource":
        if os.path.isdir(pattern):
            paths = [os.path.join(pattern, f) for f in os.listdir(pattern) if f.lower().endswith(IMAGE_EXTENSIONS)]
        else:
            paths = [p for p in glob.glob(pattern) if os.path.isfile(p)]
        # files such as ._G0010001.JPG are left behind by macOS on memory cards; they are not pictures
        paths = [p for p in paths if not os.path.basename(p).startswith(".")]
        if not paths:
            folder = pattern if os.path.isdir(pattern) else os.path.dirname(pattern) or "."
            hint = "the folder %r does not exist" % folder
            if os.path.isdir(folder):
                inside = sorted(os.listdir(folder))[:5]
                hint = "that folder holds %s" % (", ".join(inside) if inside else "nothing")
            raise FrameError("no frames match %r (%s)" % (pattern, hint))
        paths.sort(key=lambda p: natural_key(os.path.basename(p)))
        notes = []
        stamps = [exif_time(p) for p in paths]
        stamped = [i for i, s in enumerate(stamps) if s is not None]
        first_clock = stamps[0][0] if stamps[0] is not None else None
        if interval_s is not None and interval_s > 0:
            times = [i * float(interval_s) for i in range(len(paths))]
            clocks = [None if first_clock is None else first_clock + timedelta(seconds=t) for t in times]
            notes.append("Frame times come from interval_s = %g s, not from the camera's timestamps." % interval_s)
        elif len(stamped) >= 2 and 2 * len(stamped) >= len(paths):
            known = [stamps[i][0] for i in stamped]
            if not any(stamps[i][1] for i in stamped):
                # whole-second stamps: spread frames that share a second evenly through it
                i = 0
                while i < len(known):
                    j = i
                    while j + 1 < len(known) and known[j + 1] == known[i]:
                        j += 1
                    m = j - i + 1
                    for q in range(1, m):
                        known[i + q] = known[i] + timedelta(seconds=q / m)
                    i = j + 1
            secs = [(c - known[0]).total_seconds() for c in known]
            if len(stamped) < len(paths):
                # a few frames without a timestamp: place them evenly between their neighbours
                gaps = sorted((b - a) / (j - i) for i, j, a, b in zip(stamped, stamped[1:], secs, secs[1:]))
                step = gaps[len(gaps) // 2]
                filled = []
                for i in range(len(paths)):
                    if i < stamped[0]:
                        filled.append(secs[0] - (stamped[0] - i) * step)
                    elif i > stamped[-1]:
                        filled.append(secs[-1] + (i - stamped[-1]) * step)
                    else:
                        k = bisect.bisect_right(stamped, i) - 1
                        if stamped[k] == i:
                            filled.append(secs[k])
                        else:
                            f = (i - stamped[k]) / (stamped[k + 1] - stamped[k])
                            filled.append(secs[k] + f * (secs[k + 1] - secs[k]))
                notes.append("%d of %d frames have no EXIF time; times for them were filled in from the frames around them."
                             % (len(paths) - len(stamped), len(paths)))
                secs = filled
            clocks = [known[0] + timedelta(seconds=t) for t in secs]
            times = [t - secs[0] for t in secs]
            back = sum(1 for a, b in zip(times, times[1:]) if b < a)
            if back:
                notes.append("%d of %d frames have a timestamp earlier than the frame before them; frames are kept in "
                             "file-name order." % (back, len(paths)))
        else:
            times = [float(i) for i in range(len(paths))]
            clocks = [None] * len(paths)
            notes.append("%d of %d frames have no EXIF time, so frames are taken to be 1 s apart. "
                         "Set interval_s in [input] to the real spacing." % (len(paths) - len(stamped), len(paths)))
        keep = _thin(times, every_s)
        off = timedelta(seconds=float(clock_offset_s or 0.0))
        t0 = times[keep[0]]
        frames = [Frame(k, os.path.basename(paths[i]), times[i] - t0, None if clocks[i] is None else clocks[i] + off,
                        path=paths[i]) for k, i in enumerate(keep)]
        return cls("stills", frames, notes)

    # ------------------------------------------------------------------ video
    @classmethod
    def from_video(cls, path: str, every_s: float = 0.0, start_time: Optional[str] = None,
                   clock_offset_s: float = 0.0) -> "FrameSource":
        if not os.path.isfile(path):
            raise FrameError("video file %r does not exist" % path)
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise FrameError("could not open %r as a video" % path)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        notes = []
        if fps <= 0 or fps > 1000:
            fps = 30.0
            notes.append("The video does not state its frame rate; 30 frames per second assumed.")
        if count <= 0:
            raise FrameError("the video %r reports no frames" % path)
        step = max(1, int(round(every_s * fps))) if every_s and every_s > 0 else 1
        start = None if not start_time else parse_clock(start_time) + timedelta(seconds=float(clock_offset_s or 0.0))
        frames = []
        for k, vi in enumerate(range(0, count, step)):
            t = vi / fps
            frames.append(Frame(k, "f%06d" % vi, t, None if start is None else start + timedelta(seconds=t),
                                video_index=vi))
        return cls("video", frames, notes, video_path=path, fps=fps)

    # ------------------------------------------------------------------ reading
    def read(self, frame: Frame):
        """One frame as a BGR image, or None when it cannot be read."""
        if self.kind == "stills":
            return cv2.imread(frame.path, cv2.IMREAD_COLOR)
        cap = cv2.VideoCapture(self.video_path)
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame.video_index)
            ok, img = cap.read()
            return img if ok else None
        finally:
            cap.release()

    def images(self) -> Iterator:
        """Walk through the session in order, yielding (frame, image).  For video this decodes sequentially."""
        if self.kind == "stills":
            for fr in self.frames:
                yield fr, cv2.imread(fr.path, cv2.IMREAD_COLOR)
            return
        cap = cv2.VideoCapture(self.video_path)
        try:
            pos = 0
            dead = False
            for fr in self.frames:
                img = None
                if not dead:
                    while pos < fr.video_index and cap.grab():
                        pos += 1
                    if pos == fr.video_index:
                        ok, img = cap.read()
                        pos += 1
                        if not ok:
                            img, dead = None, True
                    else:
                        dead = True
                yield fr, img
        finally:
            cap.release()
