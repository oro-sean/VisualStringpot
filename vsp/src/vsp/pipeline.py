"""One session from frames to a calibrated position series."""
from __future__ import annotations

import hashlib
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Optional

import cv2
import numpy as np

from . import __version__, calibrate, measure, series, tape
from .config import Config
from .frames import FrameSource
from .markers import MarkerFinder

MARKER_FIELDS = ("corners", "raw", "rms", "white", "refined")


class SessionError(RuntimeError):
    """The session cannot be measured as configured.  The message says why and what to change."""


@dataclass
class Detections:
    """Raw per-frame numbers, before any session-level reasoning."""
    n: int
    read_ok: np.ndarray
    fixed: Optional[np.ndarray] = None           # (n, 4, 2) refined corners of the fixed marker
    moving: Optional[np.ndarray] = None
    fixed_meta: Optional[np.ndarray] = None      # (n, 3): line-fit scatter, white level, refined
    moving_meta: Optional[np.ndarray] = None
    stripe: Optional[np.ndarray] = None          # (n, len(tape.KEYS))
    patch: Optional[np.ndarray] = None

    def tape_dict(self, which):
        arr = self.stripe if which == "stripe" else self.patch
        return {k: arr[:, j] for j, k in enumerate(tape.KEYS)}


@dataclass
class Result:
    config: Config
    source: FrameSource
    detections: Detections
    tape_setup: Optional[tape.TapeSetup]
    marker_shrink: int
    series: dict                                 # method name -> measure.Series
    fuse_info: Optional[dict]
    native: np.ndarray                           # per-frame, after joining methods, before cleaning
    cleaned: np.ndarray                          # after spike removal and gap filling, native units
    method: np.ndarray                           # per-frame: markers, tape, filled or none
    quality: list                                # per-frame text
    spikes: np.ndarray
    filled: np.ndarray
    holds: list
    calibration: calibrate.Calibration
    position: np.ndarray                         # calibrated, cleaned
    raw: np.ndarray                              # calibrated, per-frame
    notes: list = field(default_factory=list)
    cache_used: bool = False
    seconds: float = 0.0


def open_source(cfg: Config) -> FrameSource:
    inp = cfg.input
    if inp.frames:
        return FrameSource.from_stills(cfg.resolve(inp.frames), every_s=inp.every_s, interval_s=inp.interval_s,
                                       clock_offset_s=inp.clock_offset_s)
    return FrameSource.from_video(cfg.resolve(inp.video), every_s=inp.every_s, start_time=inp.start_time,
                                  clock_offset_s=inp.clock_offset_s)


def sample_frame_index(cfg: Config, source: FrameSource) -> int:
    want = cfg.tape.sample_frame if cfg.tape else 1
    if isinstance(want, str):
        for fr in source.frames:
            if fr.name.lower() == want.lower() or os.path.splitext(fr.name)[0].lower() == want.lower():
                return fr.index
        raise SessionError("sample_frame %r in [tape] is not one of the frames" % want)
    if want > len(source):
        raise SessionError("sample_frame %d in [tape] is beyond the last frame (%d)" % (want, len(source)))
    return int(want) - 1


def make_tape_setup(cfg: Config, source: FrameSource):
    idx = sample_frame_index(cfg, source)
    img = source.read(source.frames[idx])
    if img is None:
        raise SessionError("the sample frame %s could not be read" % source.frames[idx].name)
    t = cfg.tape
    try:
        return tape.make_setup(img, t.stripe_box, t.patch_box, t.search, gamma=cfg.measure.gamma,
                               stripe_hue_tol=t.stripe_hue_tol, patch_hue_tol=t.patch_hue_tol, tilt_deg=t.tilt_deg)
    except tape.TapeError as exc:
        raise SessionError("Tape setup on frame %s failed: %s." % (source.frames[idx].name, exc)) from None


def probe_markers(cfg: Config, source: FrameSource, count: int = 7):
    """Look for the markers at full size on a few frames spread through the session.

    Fails early, with the IDs that were seen, when the wanted markers are not there.
    Returns the factor by which frames can be shrunk for the search without losing the markers.
    """
    m = cfg.markers
    finder = MarkerFinder(m.dictionary, (m.fixed_id, m.moving_id), gamma=cfg.measure.gamma, search=m.search)
    picks = sorted(set(np.linspace(0, len(source) - 1, min(count, len(source))).astype(int).tolist()))
    sides, seen_ids, seen = [], set(), {m.fixed_id: 0, m.moving_id: 0}
    for i in picks:
        img = source.read(source.frames[i])
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        found = finder.find(gray)
        for mid, ob in found.items():
            seen[mid] += 1
            sides.append(float(np.mean([np.linalg.norm(ob.corners[(k + 1) % 4] - ob.corners[k]) for k in range(4)])))
        if len(found) < 2:
            view = gray if m.search is None else gray[int(m.search[1]):int(m.search[3]), int(m.search[0]):int(m.search[2])]
            seen_ids.update(finder.all_ids(view))
    missing = [(name, mid) for name, mid in (("fixed_id", m.fixed_id), ("moving_id", m.moving_id)) if seen[mid] == 0]
    if missing:
        what = " and ".join("%s = %d" % kv for kv in missing)
        others = sorted(seen_ids - {m.fixed_id, m.moving_id})
        hint = ("Markers with these IDs were seen instead: %s." % ", ".join(str(i) for i in others)) if others else \
            "No marker of dictionary %s was seen at all; check the dictionary, the size of the markers in the picture " \
            "(they should be at least about 60 pixels across) and the search box." % m.dictionary
        raise SessionError("%s %s not found in any of the %d frames checked. %s"
                           % ("Marker" if len(missing) == 1 else "Markers", what + (" was" if len(missing) == 1 else " were"),
                              len(picks), hint))
    smallest = min(sides)
    shrink = 4 if smallest >= 240 else (2 if smallest >= 120 else 1)
    return shrink


def _cache_key(cfg: Config, source: FrameSource, shrink: int) -> str:
    m, t = cfg.markers, cfg.tape
    parts = dict(version=__version__, opencv=cv2.__version__, keys=list(tape.KEYS), gamma=cfg.measure.gamma, shrink=shrink,
                 markers=None if m is None else [m.dictionary, m.fixed_id, m.moving_id, m.search],
                 tape=None if t is None else [t.stripe_box, t.patch_box, t.search, str(t.sample_frame),
                                              t.stripe_hue_tol, t.patch_hue_tol, t.tilt_deg])
    if source.kind == "stills":
        files = []
        for fr in source.frames:
            st = os.stat(fr.path)
            files.append((fr.name, st.st_size, int(st.st_mtime)))
        parts["frames"] = files
    else:
        st = os.stat(source.video_path)
        parts["video"] = [os.path.basename(source.video_path), st.st_size, int(st.st_mtime),
                          [fr.video_index for fr in source.frames]]
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def _load_cache(path: str, key: str, n: int) -> Optional[Detections]:
    if not os.path.isfile(path):
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            if str(z["key"]) != key or int(z["n"]) != n:
                return None
            get = lambda k: z[k] if k in z.files else None
            return Detections(n, z["read_ok"], get("fixed"), get("moving"), get("fixed_meta"), get("moving_meta"),
                              get("stripe"), get("patch"))
    except Exception:
        return None


def _save_cache(path: str, key: str, det: Detections):
    arrays = dict(key=np.array(key), n=np.array(det.n), read_ok=det.read_ok)
    for name in ("fixed", "moving", "fixed_meta", "moving_meta", "stripe", "patch"):
        v = getattr(det, name)
        if v is not None:
            arrays[name] = v
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **arrays)


def detect(cfg: Config, source: FrameSource, tape_setup, shrink: int, workers: int = 0,
           progress: Optional[Callable] = None) -> Detections:
    """Run the per-frame detectors over the whole session, several frames at a time."""
    n = len(source)
    m = cfg.markers
    det = Detections(n, np.zeros(n, bool))
    if m is not None:
        det.fixed = np.full((n, 4, 2), np.nan)
        det.moving = np.full((n, 4, 2), np.nan)
        det.fixed_meta = np.full((n, 3), np.nan)
        det.moving_meta = np.full((n, 3), np.nan)
    if tape_setup is not None:
        det.stripe = np.full((n, len(tape.KEYS)), np.nan)
        det.patch = np.full((n, len(tape.KEYS)), np.nan)
    local = threading.local()

    def finder():
        if not hasattr(local, "finder"):
            local.finder = MarkerFinder(m.dictionary, (m.fixed_id, m.moving_id), gamma=cfg.measure.gamma,
                                        search=m.search, shrink=shrink)
        return local.finder

    def work(i, img):
        if img is None:
            return
        det.read_ok[i] = True
        if m is not None:
            found = finder().find(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            for mid, corners, meta in ((m.fixed_id, det.fixed, det.fixed_meta), (m.moving_id, det.moving, det.moving_meta)):
                ob = found.get(mid)
                if ob is not None:
                    corners[i] = ob.corners
                    meta[i] = (ob.rms, ob.white, 1.0 if ob.refined else 0.0)
        if tape_setup is not None:
            tp = tape.find_tape(img, tape_setup)
            for name, arr in (("stripe", det.stripe), ("patch", det.patch)):
                if tp[name] is not None:
                    arr[i] = [tp[name][k] for k in tape.KEYS]

    workers = workers or min(os.cpu_count() or 1, 8)
    done = [0]
    lock = threading.Lock()

    def tick():
        with lock:
            done[0] += 1
            if progress:
                progress(done[0], n)

    if source.kind == "stills":
        def job(fr):
            work(fr.index, source.read(fr))
            tick()
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(job, source.frames))
    else:
        gate = threading.Semaphore(2 * workers)

        def job(i, img):
            try:
                work(i, img)
            finally:
                gate.release()
                tick()
        with ThreadPoolExecutor(workers) as pool:
            futures = []
            for fr, img in source.images():
                gate.acquire()
                futures.append(pool.submit(job, fr.index, img))
            for f in futures:
                f.result()
    return det


def _quality(n, method, primary, secondary, spikes, filled):
    """A short text per frame: ok, or the reasons the reading is not a plain one.

    A frame read by the leading method is ok whatever the other method made of it.  A frame read by
    the other method says why the leading one failed, and a frame with no reading of its own says
    why both did.  What each method found is in the diagnostics file for every frame.
    """
    fail_flags = {"markers": ("no_fixed_marker", "no_moving_marker", "marker_size", "marker_off_axis"),
                  "tape": ("no_stripe", "no_patch", "tape_off_track", "tape_no_reading")}
    info_flags = {"markers": ("marker_unrefined",), "tape": ("stripe_end_hidden", "patch_edge_hidden")}
    out = []
    for i in range(n):
        parts = []
        for ser in (primary, secondary):
            if ser is None:
                continue
            if method[i] == ser.method:
                parts += [f for f in info_flags[ser.method] if f in ser.flags and ser.flags[f][i]]
            elif ser is primary or method[i] != primary.method:
                parts += [f for f in fail_flags[ser.method] if f in ser.flags and ser.flags[f][i]]
        if spikes[i]:
            parts.append("spike")
        if filled[i]:
            parts.append("filled")
        if method[i] == "none" and not parts:
            parts.append("no_reading")
        out.append(";".join(dict.fromkeys(parts)) if parts else "ok")
    return out


def run_session(cfg: Config, progress: Optional[Callable] = None, use_cache: bool = True) -> Result:
    """Measure a whole session.  Nothing is written except the detection cache; see report.write_outputs."""
    import time
    t_start = time.time()
    source = open_source(cfg)
    notes = list(source.notes)
    n = len(source)
    if n < 3:
        raise SessionError("The session has only %d frames; at least 3 are needed." % n)
    tape_setup = make_tape_setup(cfg, source) if cfg.tape is not None else None
    shrink = probe_markers(cfg, source) if cfg.markers is not None else 1
    cache_path = os.path.join(cfg.out_dir, "detections.npz")
    key = _cache_key(cfg, source, shrink)
    det = _load_cache(cache_path, key, n) if use_cache else None
    cache_used = det is not None
    if det is None:
        det = detect(cfg, source, tape_setup, shrink, workers=cfg.measure.workers, progress=progress)
        try:
            _save_cache(cache_path, key, det)
        except OSError:
            notes.append("The detection cache could not be written to %s." % cache_path)
    unread = int((~det.read_ok).sum())
    if unread:
        notes.append("1 frame could not be read and has no reading." if unread == 1
                     else "%d frames could not be read and have no reading." % unread)

    sers = {}
    if cfg.markers is not None:
        sers["markers"] = measure.marker_series(det.fixed, det.moving, cfg.markers.size_mm, axis_deg=cfg.markers.axis_deg,
                                                refined_fixed=det.fixed_meta[:, 2] == 1, refined_moving=det.moving_meta[:, 2] == 1)
    if cfg.tape is not None:
        sers["tape"] = measure.tape_series(det.tape_dict("stripe"), det.tape_dict("patch"), cfg.tape.patch_width_mm,
                                           cfg.tape.stripe_length_mm)
    for s in sers.values():
        notes += s.warnings
    order = [cfg.measure.prefer] + [k for k in sers if k != cfg.measure.prefer]
    order = [k for k in order if k in sers]
    primary = sers[order[0]]
    secondary = sers[order[1]] if len(order) > 1 else None
    if secondary is not None and not primary.ok.any() and secondary.ok.any():
        primary, secondary = secondary, primary             # the preferred method gave nothing at all
    if not primary.ok.any():
        raise SessionError("No frame gave a reading. " + " ".join(notes))
    fuse_info = None
    if secondary is not None:
        native, method, fuse_info = measure.fuse(primary, secondary)
        if fuse_info.get("note"):
            notes.append(fuse_info["note"])
    else:
        native = primary.native.copy()
        method = np.where(np.isfinite(native), primary.method, "").astype(object)
    if cfg.measure.invert:
        native = -native

    t = np.array([fr.t for fr in source.frames])
    c = cfg.clean
    if c.enabled:
        cleaned, spikes = series.despike(t, native, c.spike_mm)
        cleaned, filled = series.fill_gaps(t, cleaned, c.max_gap, c.max_step_mm)
    else:
        cleaned, spikes, filled = native.copy(), np.zeros(n, bool), np.zeros(n, bool)
    method = np.where(filled, "filled", method)
    method = np.where(np.isfinite(cleaned), method, "none").astype(object)
    quality = _quality(n, method, primary, secondary, spikes, filled)

    k = cfg.calibration
    holds = series.find_holds(t, cleaned, k.min_hold_s, k.hold_band_mm)
    points, problem = [], None
    try:
        if k.points:
            points = calibrate.points_from_config(cleaned, source.frames, k.points)
        elif k.holds_mm:
            points = calibrate.points_from_holds(holds, k.holds_mm)
            if points is None:
                points = []
                problem = ("holds_mm lists %d positions but %d holds were found, so the known positions were not "
                           "applied. Compare the list with the holds table below; change min_hold_s or hold_band_mm, "
                           "or name each position with [[calibration.point]]." % (len(k.holds_mm), len(holds)))
    except calibrate.CalibrationError as exc:
        points, problem = [], "The known positions were not applied: %s." % exc
    cal = calibrate.solve(points, cleaned, base_gain=k.gain, fit_gain=k.fit_gain, tolerance=k.tolerance_mm)
    if problem:
        cal.applied = False
        cal.notes.insert(0, problem)
    position = cal.apply(cleaned)
    raw = cal.apply(native)
    return Result(cfg, source, det, tape_setup, shrink, sers, fuse_info, native, cleaned, method, quality, spikes, filled,
                  holds, cal, position, raw, notes, cache_used, time.time() - t_start)
