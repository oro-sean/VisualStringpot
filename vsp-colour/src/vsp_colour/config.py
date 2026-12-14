"""The session config: one TOML file that says where the photos are, where the tapes are and how long they are."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path


class ConfigError(ValueError):
    """Something in the config is missing or does not make sense."""


@dataclass
class Target:
    box: tuple[int, int, int, int]      # rough box on the sample frame, full-frame pixels: x0, y0, x1, y1
    length_mm: float | None = None      # length along the stripe's axis


@dataclass
class KnownPoint:
    time: str                           # "YYYY-MM-DD HH:MM:SS", camera clock after clock_offset_s
    mm: float


@dataclass
class Config:
    frames: str
    region: tuple[int, int, int, int]
    stripe: Target
    patch: Target
    base: Path = Path(".")
    clock_offset_s: float = 0.0
    sample_frame: int = 0               # index, in time order, of the frame the boxes were drawn on
    clusters: int = 8
    learn_frames: int = 6
    lightness_weight: float = 0.35
    ruler: str = "patch"
    gamma: float = 2.2
    width_tolerance: float = 0.03
    spike_window: int = 5
    spike_mm: float = 0.5
    max_gap_s: float = 3.0
    known: list[KnownPoint] = field(default_factory=list)
    hold_s: float = 5.0
    fit_gain: bool = False
    offset_mm: float | None = None
    output: Path = Path("out")
    check_every: int = 250
    workers: int = 0

    def frames_glob(self) -> str:
        p = Path(self.frames)
        return str(p if p.is_absolute() else self.base / p)

    def output_dir(self) -> Path:
        return self.output if self.output.is_absolute() else self.base / self.output


def _box(v, name) -> tuple[int, int, int, int]:
    if not (isinstance(v, (list, tuple)) and len(v) == 4 and all(isinstance(x, (int, float)) for x in v)):
        raise ConfigError(f"{name} must be four numbers: [x0, y0, x1, y1] in pixels of the full photo")
    x0, y0, x1, y1 = (int(round(x)) for x in v)
    if x1 <= x0 or y1 <= y0:
        raise ConfigError(f"{name} must have x1 > x0 and y1 > y0, got {list(v)}")
    return x0, y0, x1, y1


def _inside(inner, outer, name):
    if inner[0] < outer[0] or inner[1] < outer[1] or inner[2] > outer[2] or inner[3] > outer[3]:
        raise ConfigError(f"{name} must lie inside region.crop")


def from_dict(d: dict, base: Path = Path(".")) -> Config:
    try:
        inp, region = d["input"], d["region"]
        st, pa = d["stripe"], d["patch"]
    except KeyError as e:
        raise ConfigError(f"the config needs an [{e.args[0]}] table") from None
    if "frames" not in inp:
        raise ConfigError("[input] needs frames, a pattern such as \"photos/*.JPG\"")
    crop = _box(region.get("crop"), "region.crop")
    stripe = Target(_box(st.get("box"), "stripe.box"), st.get("length_mm"))
    patch = Target(_box(pa.get("box"), "patch.box"), pa.get("length_mm"))
    _inside(stripe.box, crop, "stripe.box")
    _inside(patch.box, crop, "patch.box")

    col = d.get("colours", {})
    mea = d.get("measure", {})
    fil = d.get("filter", {})
    cal = d.get("calibration", {})
    out = d.get("output", {})

    cfg = Config(
        frames=str(inp["frames"]),
        region=crop,
        stripe=stripe,
        patch=patch,
        base=base,
        clock_offset_s=float(inp.get("clock_offset_s", 0.0)),
        sample_frame=int(inp.get("sample_frame", 0)),
        clusters=int(col.get("clusters", 8)),
        learn_frames=int(col.get("learn_frames", 6)),
        lightness_weight=float(col.get("lightness_weight", 0.35)),
        ruler=str(mea.get("ruler", "patch")),
        gamma=float(mea.get("gamma", 2.2)),
        width_tolerance=float(mea.get("width_tolerance", 0.03)),
        spike_window=int(fil.get("spike_window", 5)),
        spike_mm=float(fil.get("spike_mm", 0.5)),
        max_gap_s=float(fil.get("max_gap_s", 3.0)),
        known=[KnownPoint(str(k["time"]), float(k["mm"])) for k in cal.get("known", [])],
        hold_s=float(cal.get("hold_s", 5.0)),
        fit_gain=bool(cal.get("fit_gain", False)),
        offset_mm=None if cal.get("offset_mm") is None else float(cal["offset_mm"]),
        output=Path(out.get("folder", "out")),
        check_every=int(out.get("check_every", 250)),
        workers=int(out.get("workers", 0)),
    )
    if cfg.ruler not in ("patch", "stripe"):
        raise ConfigError("measure.ruler must be \"patch\" or \"stripe\"")
    ruler = cfg.patch if cfg.ruler == "patch" else cfg.stripe
    if not ruler.length_mm or ruler.length_mm <= 0:
        raise ConfigError(f"{cfg.ruler}.length_mm is needed, because measure.ruler = \"{cfg.ruler}\"")
    if not 2 <= cfg.clusters <= 32:
        raise ConfigError("colours.clusters must be between 2 and 32")
    if cfg.spike_window < 3 or cfg.spike_window % 2 == 0:
        raise ConfigError("filter.spike_window must be an odd number, 3 or more")
    return cfg


def load(path) -> Config:
    path = Path(path)
    try:
        with open(path, "rb") as fh:
            d = tomllib.load(fh)
    except FileNotFoundError:
        raise ConfigError(f"no config file at {path}") from None
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path} is not valid TOML: {e}") from None
    return from_dict(d, base=path.resolve().parent)


STARTER = '''\
# vsp-colour session config. Paths are relative to this file.
# All boxes are [x0, y0, x1, y1] in pixels of the full-size photo.
# Run "vsp-colour learn" after editing: it draws the boxes and what it found on the sample frame.

[input]
frames = "photos/*.JPG"
clock_offset_s = 0.0        # camera clock minus logger clock, in seconds
sample_frame = 0            # which frame (in time order) the boxes below were drawn on

[region]
crop = [1000, 1100, 3400, 2400]     # everything the tapes can reach over the whole travel, plus a margin

[stripe]                    # the fixed orange stripe
box = [2200, 1840, 3030, 1990]      # rough box around it on the sample frame
length_mm = 87.0            # only needed when measure.ruler = "stripe"

[patch]                     # the green patch on the moving part
box = [1520, 1380, 1810, 1580]      # rough box around it on the sample frame
length_mm = 34.0            # its length along the stripe, measured with calipers

[colours]
clusters = 8                # k-means colour clusters learned from a few frames
learn_frames = 6            # frames spread across the session used to learn them
lightness_weight = 0.35     # how much brightness counts against colour; lower copes better with shadow

[measure]
ruler = "patch"             # "patch": the patch length sets mm per pixel (recommended); "stripe": the stripe length
width_tolerance = 0.03      # a tape whose measured length is off by more than this fraction is not trusted

[filter]
spike_window = 5            # frames in the running median used to catch single-frame spikes
spike_mm = 0.5              # a reading further than this from the running median is replaced
max_gap_s = 3.0             # gaps up to this long are filled by straight lines

[calibration]
# Positions you know, held still for a few seconds. One point sets the zero; two or more also check the scale.
# known = [ { time = "2026-06-14 10:02:30", mm = 0.0 }, { time = "2026-06-14 10:03:10", mm = 30.0 } ]
hold_s = 5.0                # the readings this long around each time are averaged
fit_gain = false            # true: use the scale fitted to the known points instead of the ruler's
# offset_mm = 0.0           # or set the zero directly, without known points

[output]
folder = "out"
check_every = 250           # write a check picture every this many frames
workers = 0                 # 0: one per CPU core
'''
