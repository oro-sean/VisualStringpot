"""Writing a session's results: the position table, the hold table, diagnostics and a plain-text report."""
from __future__ import annotations

import datetime as _dt
import json
import math
import os

import numpy as np
import pandas as pd

from . import __version__
from .frames import format_clock


def _clock_short(dt):
    return "" if dt is None else dt.strftime("%H:%M:%S")


def _signed(fmt, v):
    """A signed number as text, without the minus sign that a tiny negative value leaves on a zero."""
    s = fmt % v
    return s.replace("-", "+") if float(s) == 0 else s


def _span_text(seconds):
    if seconds >= 5400:
        return "%.1f h" % (seconds / 3600.0)
    if seconds >= 90:
        return "%.1f min" % (seconds / 60.0)
    return "%.0f s" % seconds


def positions_frame(res) -> pd.DataFrame:
    fr = res.source.frames
    return pd.DataFrame(dict(
        frame=[f.name for f in fr],
        time=[format_clock(f.clock) for f in fr],
        t_s=np.round([f.t for f in fr], 3),
        position_mm=np.round(res.position, 3),
        raw_mm=np.round(res.raw, 3),
        method=list(res.method),
        quality=res.quality))


def holds_frame(res) -> pd.DataFrame:
    fr = res.source.frames
    cal = res.calibration
    known = {(p.first, p.last): p.mm for p in cal.points}
    rows = []
    for k, h in enumerate(res.holds):
        pos = float(cal.apply(h.value))
        mm = known.get((h.first, h.last))
        rows.append(dict(hold=k + 1, start_frame=fr[h.first].name, end_frame=fr[h.last].name,
                         start_time=format_clock(fr[h.first].clock), end_time=format_clock(fr[h.last].clock),
                         start_s=round(h.t0, 3), end_s=round(h.t1, 3), frames=h.n, position_mm=round(pos, 3),
                         spread_mm=round(abs(cal.gain) * h.spread, 3),
                         known_mm=None if mm is None else mm, error_mm=None if mm is None else round(pos - mm, 3)))
    return pd.DataFrame(rows, columns=["hold", "start_frame", "end_frame", "start_time", "end_time", "start_s", "end_s",
                                       "frames", "position_mm", "spread_mm", "known_mm", "error_mm"])


def diagnostics_frame(res) -> pd.DataFrame:
    fr = res.source.frames
    d = dict(frame=[f.name for f in fr], t_s=np.round([f.t for f in fr], 3), native_mm=res.native,
             cleaned_native_mm=res.cleaned)
    det = res.detections
    if det.fixed is not None:
        d.update(fixed_x_px=det.fixed[:, :, 0].mean(1), fixed_y_px=det.fixed[:, :, 1].mean(1),
                 moving_x_px=det.moving[:, :, 0].mean(1), moving_y_px=det.moving[:, :, 1].mean(1),
                 fixed_edge_scatter_px=det.fixed_meta[:, 0], moving_edge_scatter_px=det.moving_meta[:, 0],
                 fixed_white_level=det.fixed_meta[:, 1], moving_white_level=det.moving_meta[:, 1])
    for ser in res.series.values():
        d.update(ser.columns)
        for name, flag in ser.flags.items():
            d["flag_" + name] = flag.astype(int)
    df = pd.DataFrame(d)
    num = df.select_dtypes(include=[np.floating]).columns
    df[num] = df[num].round(4)
    return df


def summary(res) -> dict:
    """Everything the report says, as plain data (also written as report.json)."""
    cfg, src, cal = res.config, res.source, res.calibration
    fr = src.frames
    n = len(fr)
    t = np.array([f.t for f in fr])
    counts = {m: int(np.sum(res.method == m)) for m in ("markers", "tape", "filled", "none")}
    out = dict(
        version=__version__, config=cfg.path, written=_dt.datetime.now().isoformat(timespec="seconds"),
        session=dict(kind=src.kind, frames=n, first=fr[0].name, last=fr[-1].name,
                     start=format_clock(fr[0].clock), end=format_clock(fr[-1].clock),
                     seconds=float(t[-1] - t[0]), median_interval_s=float(np.median(np.diff(t))) if n > 1 else None,
                     unreadable=int((~res.detections.read_ok).sum())),
        readings=dict(frames=n, with_reading=int(np.isfinite(res.position).sum()), by_method=counts,
                      spikes_replaced=int(res.spikes.sum()), gaps_filled=int(res.filled.sum()),
                      position_min_mm=float(np.nanmin(res.position)), position_max_mm=float(np.nanmax(res.position))),
        methods={k: dict(info=s.info, flags={f: int(v.sum()) for f, v in s.flags.items()}) for k, s in res.series.items()},
        match=res.fuse_info,
        holds=json.loads(holds_frame(res).to_json(orient="records")),
        calibration=dict(applied=cal.applied, source=cal.source, gain=cal.gain, offset_mm=cal.offset,
                         direction_reversed=cal.reversed, used_fitted_scale=cal.used_fitted_scale,
                         fitted_scale=cal.fitted_gain, fitted_scale_uncertainty=cal.fitted_gain_se,
                         errors_own_scale_mm=[float(e) for e in cal.errors_own_scale],
                         errors_fitted_scale_mm=[float(e) for e in cal.errors_fitted_scale],
                         known_mm=[p.mm for p in cal.points], measured_native_mm=[p.native for p in cal.points],
                         tolerance_mm=cal.tolerance, worst_error_mm=cal.worst_error, passed=cal.passed, notes=cal.notes),
        notes=list(res.notes), marker_search_shrink=res.marker_shrink, cache_used=res.cache_used,
        seconds=round(res.seconds, 1))
    return out


def report_text(res, files=None) -> str:
    cfg, src, cal = res.config, res.source, res.calibration
    s = summary(res)
    fr = src.frames
    n = len(fr)
    L = []
    add = L.append
    add("vsp %s   position from frames" % __version__)
    add("Config   %s" % cfg.path)
    add("Written  %s%s" % (s["written"].replace("T", " "), "   (detections reused from the last run)" if res.cache_used else ""))
    add("")
    add("SESSION")
    ses = s["session"]
    add("  Frames        %d %s, %s to %s" % (n, "stills" if src.kind == "stills" else "video frames", fr[0].name, fr[-1].name))
    if fr[0].clock is not None:
        add("  Camera clock  %s to %s (%s)" % (fr[0].clock.strftime("%Y-%m-%d %H:%M:%S"), _clock_short(fr[-1].clock),
                                               _span_text(ses["seconds"])))
    else:
        add("  Length        %s (no clock times)" % _span_text(ses["seconds"]))
    if ses["median_interval_s"] is not None:
        add("  Spacing       %.3g s between frames" % ses["median_interval_s"])
    if "markers" in res.series:
        m, i, f = cfg.markers, res.series["markers"].info, res.series["markers"].flags
        add("")
        add("MARKERS  (%s, fixed id %d, moving id %d, %g mm)" % (m.dictionary, m.fixed_id, m.moving_id, m.size_mm))
        add("  Both found           %d of %d frames (%.1f %%)" % (i.get("frames_with_both", 0), n, 100.0 * i.get("frames_with_both", 0) / n))
        if "axis_deg" in i:
            src_txt = {"session": "found from this session", "config": "set in the config",
                       "marker": "taken from the marker's edge, too little travel to find it"}[i["axis_source"]]
            add("  Direction of travel  %.1f deg from the picture's x axis, %s" % (i["axis_deg"], src_txt))
            add("  Travel seen          %.0f px" % i["travel_px"])
            lo, hi = i["scale_at_ends_px_per_mm"]
            add("  Scale along travel   %.2f to %.2f px/mm, from the moving marker's own size (%s)" % (min(lo, hi), max(lo, hi), i["scale_model"]))
            add("  Scale at fixed marker %.2f px/mm" % i["fixed_marker_px_per_mm"])
            add("  Dropped by checks    wrong size %d, off the travel line %d" % (int(f["marker_size"].sum()), int(f["marker_off_axis"].sum())))
    if "tape" in res.series:
        tp, i, f = cfg.tape, res.series["tape"].info, res.series["tape"].flags
        add("")
        add("TAPE  (patch %g mm)" % tp.patch_width_mm)
        add("  Both measured        %d of %d frames (%.1f %%)" % (i.get("frames_with_both", 0), n, 100.0 * i.get("frames_with_both", 0) / n))
        if "scale_px_per_mm" in i:
            lo, hi = i["scale_at_ends_px_per_mm"]
            add("  Travel seen          %.0f px" % i["travel_px"])
            add("  Scale along travel   %.2f to %.2f px/mm, from the patch's own width (%s)" % (min(lo, hi), max(lo, hi), i["scale_model"]))
            if "stripe_px_per_mm" in i:
                add("  Scale at the stripe  %.2f px/mm, so one scale for the whole picture would be %.0f %% out"
                    % (i["stripe_px_per_mm"], abs(i["one_scale_error_pct"])))
            if i.get("track_deg") is not None:
                add("  Direction of travel  %.1f deg from the stripe in the picture, allowed for in the reading" % i["track_deg"])
            else:
                add("  Direction of travel  taken to be along the stripe, too little travel to find it")
            add("  Read from one edge   stripe %d frames, patch %d frames (the other end or edge was hidden)"
                % (i["stripe_ends_repaired"], int(f["patch_edge_hidden"].sum())))
            add("  Dropped by checks    off the track %d, no usable edge %d" % (int(f["tape_off_track"].sum()), int(f["tape_no_reading"].sum())))
    if res.fuse_info and res.fuse_info.get("matched"):
        fi = res.fuse_info
        add("")
        add("%s AGAINST %s" % (fi["primary"].upper(), fi["secondary"].upper()))
        add("  Compared on %d frames: typical difference %.3f mm, 95 %% within %.3f mm, scale ratio %.4f"
            % (fi["frames_compared"], fi["agreement_sigma_mm"], fi["agreement_p95_mm"], fi["scale_ratio"]))
        add("  %s filled %d frames that %s could not read" % (fi["secondary"].capitalize(), fi["filled"], fi["primary"]))
    add("")
    add("READINGS")
    rd = s["readings"]
    by = rd["by_method"]
    parts = ", ".join("%s %d" % (k, v) for k, v in by.items() if v and k != "none")
    add("  With a reading   %d of %d frames (%.1f %%): %s" % (rd["with_reading"], n, 100.0 * rd["with_reading"] / n, parts))
    add("  Spikes replaced  %d      Gaps filled  %d frames      No reading  %d" % (rd["spikes_replaced"], rd["gaps_filled"], by["none"]))
    add("  Range            %.2f to %.2f mm" % (rd["position_min_mm"], rd["position_max_mm"]))
    add("")
    k = cfg.calibration
    add("HOLDS  (still for %g s or more, within +-%g mm)" % (k.min_hold_s, k.hold_band_mm))
    if not res.holds:
        add("  none found")
    else:
        known_at = {(p.first, p.last): p.mm for p in cal.points}
        add("   #   start     end       seconds  frames  position mm  spread mm  known mm  error mm")
        for j, h in enumerate(res.holds):
            a = _clock_short(fr[h.first].clock) if fr[h.first].clock is not None else "%8.1f" % h.t0
            b = _clock_short(fr[h.last].clock) if fr[h.last].clock is not None else "%8.1f" % h.t1
            pos = float(cal.apply(h.value))
            mm = known_at.get((h.first, h.last))
            known = "" if mm is None else "%8.2f" % mm
            err = "" if mm is None else _signed("%+8.2f", pos - mm)
            add("  %2d   %8s  %8s  %7.0f  %6d  %11.2f  %9.3f  %8s  %8s" % (j + 1, a, b, h.t1 - h.t0, h.n, pos,
                                                                    abs(cal.gain) * h.spread, known, err))
    add("")
    add("KNOWN POSITIONS")
    if not cal.points:
        for note in cal.notes:
            add("  " + note)
    else:
        add("  %d used.  Error at each, in mm:" % len(cal.points))
        add("      known    measured   tool's own scale   scale fitted to these")
        for j, p in enumerate(cal.points):
            own = cal.errors_own_scale[j]
            fit = _signed("%+.2f", cal.errors_fitted_scale[j]) if cal.errors_fitted_scale else "   -"
            shown = cal.apply(p.native)
            add("    %7.2f   %8.2f   %s   %s" % (p.mm, shown, _signed("%+16.2f", own), fit))
        if cal.fitted_gain is not None:
            pct = 100.0 * (cal.fitted_gain - 1.0)
            unc = "" if cal.fitted_gain_se is None else ", give or take %.2f %%" % (100.0 * cal.fitted_gain_se)
            add("  Scale check: the known positions ask for a scale %.2f %% %s than the tool's own%s."
                % (abs(pct), "larger" if pct >= 0 else "smaller", unc))
        if cal.reversed:
            add("  The known positions run against the tool's default direction, so the sign was flipped.")
        add("  Applied: %s." % ("the scale fitted to the known positions (fit_gain = true)" if cal.used_fitted_scale
                               else ("the tool's own scale" if k.gain is None else "the tool's own scale times gain = %g" % k.gain)))
        if cal.passed is not None:
            add("  Worst error %.2f mm against a tolerance of %g mm: %s" % (cal.worst_error, cal.tolerance, "PASS" if cal.passed else "FAIL"))
        for note in cal.notes:
            add("  " + note)
    if res.notes:
        add("")
        add("NOTES")
        for note in res.notes:
            add("  - " + note)
    if files:
        add("")
        add("FILES  in %s" % cfg.out_dir)
        for name, what in files:
            add("  %-18s %s" % (name, what))
    return "\n".join(L) + "\n"


def write_outputs(res, overlays: bool = True, plot: bool = True, progress=None) -> dict:
    """Write every output file of a session into the config's output folder.  Returns {name: path}."""
    from . import overlay as _overlay
    out = res.config.out_dir
    os.makedirs(out, exist_ok=True)
    files = [("positions.csv", "time, position and quality for every frame"),
             ("holds.csv", "the stretches where the position was held still"),
             ("diagnostics.csv", "the numbers behind every frame's reading"),
             ("report.txt", "this report"), ("report.json", "the same facts for a program to read")]
    positions_frame(res).to_csv(os.path.join(out, "positions.csv"), index=False)
    holds_frame(res).to_csv(os.path.join(out, "holds.csv"), index=False)
    diagnostics_frame(res).to_csv(os.path.join(out, "diagnostics.csv"), index=False)
    extra = []
    if overlays and res.config.output.overlays > 0:
        count = _overlay.write_overlays(res, os.path.join(out, "overlays"), progress=progress)
        files.append(("overlays/", "%d check pictures with the detections drawn on" % count))
    if plot and res.config.output.plot:
        from . import plot as _plot
        why = _plot.write_plot(res, os.path.join(out, "series.png"))
        if why is None:
            files.append(("series.png", "position against time"))
        else:
            extra.append(why)
    res.notes.extend(extra)
    with open(os.path.join(out, "report.json"), "w") as fh:
        json.dump(plain(summary(res)), fh, indent=1, allow_nan=False)
    text = report_text(res, files)
    with open(os.path.join(out, "report.txt"), "w") as fh:
        fh.write(text)
    return dict(text=text, dir=out, files=[f for f, _ in files])


def plain(o):
    """The same data with numpy types turned into plain ones and not-a-number turned into null, so that
    any JSON reader accepts it."""
    if isinstance(o, dict):
        return {str(k): plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [plain(v) for v in o]
    if isinstance(o, np.ndarray):
        return plain(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(o) else None
    if o is None or isinstance(o, str):
        return o
    return str(o)
