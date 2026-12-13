"""The session config: one TOML file that says where the frames are and what is in them."""
from __future__ import annotations

import datetime as _dt
import difflib
import math
import os
from dataclasses import dataclass, field
from typing import Optional

try:                                    # Python 3.11 and later
    import tomllib as _toml
except ModuleNotFoundError:             # Python 3.10
    import tomli as _toml

from .markers import DICTIONARIES


class ConfigError(ValueError):
    """Something in the config file is missing or wrong.  The message says what and where."""


@dataclass
class InputCfg:
    frames: Optional[str] = None
    video: Optional[str] = None
    every_s: float = 0.0
    interval_s: Optional[float] = None
    clock_offset_s: float = 0.0
    start_time: Optional[str] = None


@dataclass
class OutputCfg:
    dir: str = "out"
    overlays: int = 12
    plot: bool = True


@dataclass
class MarkersCfg:
    size_mm: float = 0.0
    dictionary: str = "4x4_50"
    fixed_id: int = 0
    moving_id: int = 1
    axis_deg: Optional[float] = None
    search: Optional[list] = None


@dataclass
class TapeCfg:
    stripe_box: list = field(default_factory=list)
    patch_box: list = field(default_factory=list)
    search: list = field(default_factory=list)
    patch_width_mm: float = 0.0
    sample_frame: object = 1
    stripe_length_mm: Optional[float] = None
    stripe_hue_tol: float = 7.0
    patch_hue_tol: float = 12.0
    tilt_deg: Optional[float] = None


@dataclass
class MeasureCfg:
    gamma: float = 2.2
    prefer: str = "markers"
    invert: bool = False
    workers: int = 0


@dataclass
class CleanCfg:
    enabled: bool = True
    spike_mm: float = 0.3
    max_gap: int = 5
    max_step_mm: float = 0.5


@dataclass
class PointCfg:
    mm: float
    start: object
    end: object


@dataclass
class CalibrationCfg:
    holds_mm: Optional[list] = None
    min_hold_s: float = 5.0
    hold_band_mm: float = 0.3
    tolerance_mm: float = 1.0
    fit_gain: bool = False
    gain: Optional[float] = None
    points: list = field(default_factory=list)


@dataclass
class Config:
    path: str
    base_dir: str
    input: InputCfg
    output: OutputCfg
    markers: Optional[MarkersCfg]
    tape: Optional[TapeCfg]
    measure: MeasureCfg
    clean: CleanCfg
    calibration: CalibrationCfg

    def resolve(self, p: str) -> str:
        """A path from the config file, taken relative to the folder the config file is in."""
        p = os.path.expanduser(p)
        return p if os.path.isabs(p) else os.path.normpath(os.path.join(self.base_dir, p))

    @property
    def out_dir(self) -> str:
        return self.resolve(self.output.dir)


# ---------------------------------------------------------------------------- checks
def _where(table, key):
    return "%s in [%s]" % (key, table)


def _number(table, key, v, lo=None, hi=None, allow_nan=False):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ConfigError("%s must be a number, not %r" % (_where(table, key), v))
    v = float(v)
    if math.isnan(v):
        if allow_nan:
            return v
        raise ConfigError("%s must be a number, not nan" % _where(table, key))
    if lo is not None and v < lo:
        raise ConfigError("%s must be at least %g (it is %g)" % (_where(table, key), lo, v))
    if hi is not None and v > hi:
        raise ConfigError("%s must be at most %g (it is %g)" % (_where(table, key), hi, v))
    return v


def _integer(table, key, v, lo=None, hi=None):
    if isinstance(v, bool) or not isinstance(v, int):
        raise ConfigError("%s must be a whole number, not %r" % (_where(table, key), v))
    if lo is not None and v < lo:
        raise ConfigError("%s must be at least %d (it is %d)" % (_where(table, key), lo, v))
    if hi is not None and v > hi:
        raise ConfigError("%s must be at most %d (it is %d)" % (_where(table, key), hi, v))
    return v


def _boolean(table, key, v):
    if not isinstance(v, bool):
        raise ConfigError("%s must be true or false, not %r" % (_where(table, key), v))
    return v


def _text(table, key, v):
    if not isinstance(v, str) or not v.strip():
        raise ConfigError("%s must be text in quotes" % _where(table, key))
    return v


def _box(table, key, v):
    if not isinstance(v, list) or len(v) != 4 or any(isinstance(q, bool) or not isinstance(q, (int, float)) for q in v):
        raise ConfigError("%s must be four numbers [x0, y0, x1, y1] in pixels of the full frame" % _where(table, key))
    x0, y0, x1, y1 = [float(q) for q in v]
    if x1 <= x0 or y1 <= y0:
        raise ConfigError("%s must have x1 greater than x0 and y1 greater than y0 (it is %s)" % (_where(table, key), v))
    return [x0, y0, x1, y1]


def _known_keys(table, got: dict, allowed):
    for key in got:
        if key not in allowed:
            near = difflib.get_close_matches(key, allowed, n=1)
            hint = "; did you mean %r?" % near[0] if near else ""
            raise ConfigError("unknown setting %r in [%s]%s" % (key, table, hint))


def _table(raw, name):
    t = raw.get(name)
    if t is None:
        return None
    if not isinstance(t, dict):
        raise ConfigError("[%s] must be a table of settings" % name)
    return t


def parse_config(raw: dict, path: str = "config.toml") -> Config:
    """Check a parsed TOML document and turn it into a Config."""
    _known_keys("the file", raw, ["input", "output", "markers", "tape", "measure", "clean", "calibration"])
    base = os.path.dirname(os.path.abspath(path))

    t = _table(raw, "input")
    if t is None:
        raise ConfigError("the config needs an [input] table with frames = \"...\" or video = \"...\"")
    _known_keys("input", t, ["frames", "video", "every_s", "interval_s", "clock_offset_s", "start_time"])
    inp = InputCfg()
    if ("frames" in t) == ("video" in t):
        raise ConfigError("[input] needs exactly one of frames = \"...\" (stills) or video = \"...\"")
    if "frames" in t:
        inp.frames = _text("input", "frames", t["frames"])
    else:
        inp.video = _text("input", "video", t["video"])
    if "every_s" in t:
        inp.every_s = _number("input", "every_s", t["every_s"], lo=0)
    if "interval_s" in t:
        inp.interval_s = _number("input", "interval_s", t["interval_s"], lo=1e-6)
    if "clock_offset_s" in t:
        inp.clock_offset_s = _number("input", "clock_offset_s", t["clock_offset_s"])
    if "start_time" in t:
        v = t["start_time"]
        inp.start_time = v.isoformat(sep=" ") if isinstance(v, _dt.datetime) else _text("input", "start_time", v)

    out = OutputCfg()
    t = _table(raw, "output") or {}
    _known_keys("output", t, ["dir", "overlays", "plot"])
    if "dir" in t:
        out.dir = _text("output", "dir", t["dir"])
    if "overlays" in t:
        out.overlays = _integer("output", "overlays", t["overlays"], lo=0, hi=500)
    if "plot" in t:
        out.plot = _boolean("output", "plot", t["plot"])

    markers = None
    t = _table(raw, "markers")
    if t is not None:
        _known_keys("markers", t, ["size_mm", "dictionary", "fixed_id", "moving_id", "axis_deg", "search"])
        if "size_mm" not in t:
            raise ConfigError("[markers] needs size_mm: the side of the black square, measured on the print")
        markers = MarkersCfg(size_mm=_number("markers", "size_mm", t["size_mm"], lo=1.0))
        if "dictionary" in t:
            markers.dictionary = _text("markers", "dictionary", t["dictionary"]).lower()
            if markers.dictionary not in DICTIONARIES:
                raise ConfigError("dictionary in [markers] must be one of %s" % ", ".join(sorted(DICTIONARIES)))
        if "fixed_id" in t:
            markers.fixed_id = _integer("markers", "fixed_id", t["fixed_id"], lo=0)
        if "moving_id" in t:
            markers.moving_id = _integer("markers", "moving_id", t["moving_id"], lo=0)
        if markers.fixed_id == markers.moving_id:
            raise ConfigError("fixed_id and moving_id in [markers] must be two different markers")
        if "axis_deg" in t:
            markers.axis_deg = _number("markers", "axis_deg", t["axis_deg"], lo=-360, hi=360)
        if "search" in t:
            markers.search = _box("markers", "search", t["search"])

    tape = None
    t = _table(raw, "tape")
    if t is not None:
        _known_keys("tape", t, ["stripe_box", "patch_box", "search", "patch_width_mm", "sample_frame",
                                "stripe_length_mm", "stripe_hue_tol", "patch_hue_tol", "tilt_deg"])
        for key in ("stripe_box", "patch_box", "search", "patch_width_mm"):
            if key not in t:
                raise ConfigError("[tape] needs %s" % key)
        tape = TapeCfg(stripe_box=_box("tape", "stripe_box", t["stripe_box"]),
                       patch_box=_box("tape", "patch_box", t["patch_box"]),
                       search=_box("tape", "search", t["search"]),
                       patch_width_mm=_number("tape", "patch_width_mm", t["patch_width_mm"], lo=1.0))
        if "sample_frame" in t:
            v = t["sample_frame"]
            if isinstance(v, str) and v.strip():
                tape.sample_frame = v.strip()
            else:
                tape.sample_frame = _integer("tape", "sample_frame", v, lo=1)
        if "stripe_length_mm" in t:
            tape.stripe_length_mm = _number("tape", "stripe_length_mm", t["stripe_length_mm"], lo=1.0)
        if "stripe_hue_tol" in t:
            tape.stripe_hue_tol = _number("tape", "stripe_hue_tol", t["stripe_hue_tol"], lo=1, hi=60)
        if "patch_hue_tol" in t:
            tape.patch_hue_tol = _number("tape", "patch_hue_tol", t["patch_hue_tol"], lo=1, hi=60)
        if "tilt_deg" in t:
            tape.tilt_deg = _number("tape", "tilt_deg", t["tilt_deg"], lo=-180, hi=180)

    if markers is None and tape is None:
        raise ConfigError("the config needs a [markers] table, a [tape] table, or both")

    measure = MeasureCfg()
    t = _table(raw, "measure") or {}
    _known_keys("measure", t, ["gamma", "prefer", "invert", "workers"])
    if "gamma" in t:
        measure.gamma = _number("measure", "gamma", t["gamma"], lo=1.0, hi=3.0)
    if "prefer" in t:
        measure.prefer = _text("measure", "prefer", t["prefer"]).lower()
        if measure.prefer not in ("markers", "tape"):
            raise ConfigError('prefer in [measure] must be "markers" or "tape"')
    if "invert" in t:
        measure.invert = _boolean("measure", "invert", t["invert"])
    if "workers" in t:
        measure.workers = _integer("measure", "workers", t["workers"], lo=0, hi=64)

    clean = CleanCfg()
    t = _table(raw, "clean") or {}
    _known_keys("clean", t, ["enabled", "spike_mm", "max_gap", "max_step_mm"])
    if "enabled" in t:
        clean.enabled = _boolean("clean", "enabled", t["enabled"])
    if "spike_mm" in t:
        clean.spike_mm = _number("clean", "spike_mm", t["spike_mm"], lo=0)
    if "max_gap" in t:
        clean.max_gap = _integer("clean", "max_gap", t["max_gap"], lo=0, hi=10000)
    if "max_step_mm" in t:
        clean.max_step_mm = _number("clean", "max_step_mm", t["max_step_mm"], lo=0)

    cal = CalibrationCfg()
    t = _table(raw, "calibration") or {}
    _known_keys("calibration", t, ["holds_mm", "min_hold_s", "hold_band_mm", "tolerance_mm", "fit_gain", "gain", "point"])
    if "holds_mm" in t:
        v = t["holds_mm"]
        if not isinstance(v, list) or not v:
            raise ConfigError("holds_mm in [calibration] must be a list of positions in millimetres")
        cal.holds_mm = [_number("calibration", "holds_mm", q, allow_nan=True) for q in v]
        if all(math.isnan(q) for q in cal.holds_mm):
            raise ConfigError("holds_mm in [calibration] needs at least one position that is not nan")
    if "min_hold_s" in t:
        cal.min_hold_s = _number("calibration", "min_hold_s", t["min_hold_s"], lo=0.1)
    if "hold_band_mm" in t:
        cal.hold_band_mm = _number("calibration", "hold_band_mm", t["hold_band_mm"], lo=0.01)
    if "tolerance_mm" in t:
        cal.tolerance_mm = _number("calibration", "tolerance_mm", t["tolerance_mm"], lo=0.001)
    if "fit_gain" in t:
        cal.fit_gain = _boolean("calibration", "fit_gain", t["fit_gain"])
    if "gain" in t:
        cal.gain = _number("calibration", "gain", t["gain"], lo=0.5, hi=2.0)
    pts = t.get("point", [])
    if not isinstance(pts, list):
        raise ConfigError("known positions are written as [[calibration.point]] tables")
    for k, p in enumerate(pts):
        name = "calibration.point %d" % (k + 1)
        _known_keys(name, p, ["mm", "start", "end"])
        for key in ("mm", "start", "end"):
            if key not in p:
                raise ConfigError("[[calibration.point]] number %d needs %s" % (k + 1, key))
        for key in ("start", "end"):
            if isinstance(p[key], bool) or not isinstance(p[key], (str, int, float, _dt.time, _dt.datetime)):
                raise ConfigError("%s in [[calibration.point]] number %d must be a time, a file name or seconds from "
                                  "the start" % (key, k + 1))
        cal.points.append(PointCfg(_number(name, "mm", p["mm"]), p["start"], p["end"]))
    if cal.holds_mm and cal.points:
        raise ConfigError("[calibration] has both holds_mm and [[calibration.point]] tables; use one or the other")
    if cal.fit_gain and cal.gain is not None:
        raise ConfigError("[calibration] has both fit_gain = true and a gain; use one or the other")

    return Config(os.path.abspath(path), base, inp, out, markers, tape, measure, clean, cal)


def load_config(path: str) -> Config:
    if not os.path.isfile(path):
        raise ConfigError("config file %r does not exist" % path)
    with open(path, "rb") as fh:
        try:
            raw = _toml.load(fh)
        except _toml.TOMLDecodeError as exc:
            raise ConfigError("%s is not valid TOML: %s" % (path, exc)) from None
    return parse_config(raw, path)


TEMPLATE = '''# vsp session config.  Lines that start with # are notes or switched-off settings.
# Paths are taken relative to this file.  Pixel positions are in the full frame, x across, y down.

[input]
frames = "frames/*.JPG"          # stills: a pattern or a folder.  Or use video = "GX010123.MP4"
# every_s = 0.5                  # keep one frame every so many seconds (0 keeps them all)
# interval_s = 0.5               # seconds between stills, if the camera's timestamps are missing or wrong
# clock_offset_s = 0.0           # added to every time, to line the camera clock up with another logger
# start_time = "2026-06-01 10:00:00"   # video only: clock time of the first frame

[output]
dir = "out"
overlays = 12                    # how many check pictures to write (problem frames are added on top)

# Printed markers: one on the deck (fixed), one on the part that moves.  Print them with "vsp markers".
[markers]
size_mm = 22.0                   # side of the black square, measured on your print with calipers
fixed_id = 0
moving_id = 1
# dictionary = "4x4_50"
# search = [0, 0, 4000, 3000]    # look for markers only inside this box (faster on big frames)
# axis_deg = 0.0                 # direction of travel in the picture; worked out from the session when left out

# Coloured tape: a fixed stripe and a patch on the moving part.  Delete this table if you only use markers.
# Read the boxes off the picture that "vsp preview" writes.  They only need to be rough.
# [tape]
# sample_frame = 1                       # frame the boxes were read from: a number (1 = first) or a file name
# stripe_box = [1150, 750, 1960, 910]    # rough box around the fixed stripe
# patch_box = [650, 290, 930, 470]       # rough box around the moving patch on that frame
# search = [350, 210, 2130, 1200]        # area that holds both tapes over the whole travel
# patch_width_mm = 34.0                  # length of the moving patch, end to end, measured with calipers
# stripe_length_mm = 87.0                # optional, only used for a cross-check in the report

[measure]
# prefer = "markers"             # which method leads when both are set up; the other fills its gaps
# invert = false                 # flip the direction that counts as positive
# gamma = 2.2                    # tone curve of the camera; leave alone unless the dock test says otherwise

[clean]
# enabled = true                 # replace single-frame spikes and fill short gaps (raw values are kept too)
# spike_mm = 0.3                 # a single reading this far from both its neighbours is a spike
# max_gap = 5                    # longest run of missing frames that is filled in
# max_step_mm = 0.5              # ...and only where the readings before and after the gap differ by less than this

[calibration]
# Known positions, in the order they were held.  The tool finds the holds itself.  Use nan to skip one.
# holds_mm = [0.0, 10.0, 20.0, 30.0, 40.0, 30.0, 20.0, 10.0, 0.0]
# min_hold_s = 5.0
# tolerance_mm = 1.0             # pass mark for the dock test
# fit_gain = false               # true: also correct the scale from the known positions
# gain = 1.0                     # a scale correction carried over from an earlier dock test

# Or name each known position yourself (times are the camera clock, file names work too):
# [[calibration.point]]
# mm = 0.0
# start = "10:02:05"
# end = "10:02:15"
'''
