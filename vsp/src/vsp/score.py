"""Compare a run on synthetic frames with the true travel that was used to draw them."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

CONDITIONS = ("clean", "shadow", "glare", "passing object", "water drops", "rope over patch", "bad exposure")


def _conditions(frames: pd.DataFrame) -> pd.DataFrame:
    from .synth import ROPE_AT_MM
    c = pd.DataFrame(index=frames.index)
    c["shadow"] = frames["shadow"].notna()
    c["glare"] = frames["glare"].notna()
    c["passing object"] = frames["occ"].notna()
    c["water drops"] = frames["droplets"].astype(bool)
    c["rope over patch"] = frames["s"] > ROPE_AT_MM
    c["bad exposure"] = (frames["gain"] < 0.3) | (frames["gain"] > 1.8)
    c["clean"] = ~c.any(axis=1)
    return c


def score_run(positions_csv: str, truth_json: str) -> dict:
    """Returns coverage, the scale error of the tool's output, and error statistics in millimetres.

    Two sets of errors are given.  "Offset removed" compares travel only: the constant difference
    between output and truth is taken out first, which is right for a run with no known position.
    "As written" compares the output directly, which is right for a calibrated run.
    """
    pos = pd.read_csv(positions_csv)
    with open(truth_json) as fh:
        truth = json.load(fh)
    frames = pd.DataFrame(truth["frames"]).set_index("file")
    pos = pos.set_index("frame")
    common = [f for f in pos.index if f in frames.index]
    if len(common) < 3:
        raise ValueError("the run and the truth file share only %d frames" % len(common))
    frames = frames.loc[common]
    est = pos.loc[common, "position_mm"].to_numpy(dtype=float)
    raw = pos.loc[common, "raw_mm"].to_numpy(dtype=float)
    s = frames["s"].to_numpy(dtype=float)
    ok = np.isfinite(est)
    cond = _conditions(frames)

    def fit(y):
        k = np.isfinite(y)
        b, a = np.polyfit(s[k], y[k], 1)
        for _ in range(10):
            r = y - (a + b * s)
            sig = 1.4826 * np.nanmedian(np.abs(r[k] - np.nanmedian(r[k])))
            keep = k & (np.abs(r - np.nanmedian(r[k])) < max(4 * sig, 1e-9))
            if keep.sum() < 3:
                break
            b, a = np.polyfit(s[keep], y[keep], 1)
        return a, b

    a, b = fit(est)
    sign = 1.0 if b >= 0 else -1.0
    est, raw, a, b = sign * est, sign * raw, sign * a, sign * b

    def stats(err):
        e = err[np.isfinite(err)]
        if e.size == 0:
            return dict(frames=0)
        return dict(frames=int(e.size), rms_mm=float(np.sqrt(np.mean(e ** 2))), p95_mm=float(np.percentile(np.abs(e), 95)),
                    max_mm=float(np.max(np.abs(e))), over_1mm_pct=float(100.0 * np.mean(np.abs(e) > 1.0)),
                    over_0p2mm_pct=float(100.0 * np.mean(np.abs(e) > 0.2)))

    rel = est - s - np.nanmedian(est - s)
    rel_raw = raw - s - np.nanmedian(raw - s)
    line = est - (a + b * s)
    out = dict(
        frames=int(len(common)), with_reading=int(ok.sum()), coverage_pct=float(100.0 * ok.mean()),
        by_method=pos.loc[common, "method"].value_counts().to_dict(),
        direction_reversed=bool(sign < 0),
        scale_error_pct=float(100.0 * (b - 1.0)),
        noise_mm=float(1.4826 * np.nanmedian(np.abs(line[ok] - np.nanmedian(line[ok])))),
        offset_removed=stats(rel), offset_removed_before_cleaning=stats(rel_raw), as_written=stats(est - s),
        about_best_line=stats(line),
        by_condition={name: dict(frames=int(cond[name].sum()),
                                 coverage_pct=float(100.0 * ok[cond[name].to_numpy()].mean()) if cond[name].any() else None,
                                 **{k: v for k, v in stats(rel[cond[name].to_numpy()]).items() if k != "frames"})
                      for name in CONDITIONS})
    holds = truth.get("holds_mm")
    if holds:
        out["true_holds_mm"] = holds
    return out


def score_text(sc: dict) -> str:
    L = []
    add = L.append
    add("Frames compared      %d, with a reading %d (%.1f %%)" % (sc["frames"], sc["with_reading"], sc["coverage_pct"]))
    add("Read by              %s" % ", ".join("%s %d" % kv for kv in sc["by_method"].items()))
    add("Scale error          %+.3f %%   (slope of output against true travel)" % sc["scale_error_pct"])
    add("Frame-to-frame noise %.3f mm" % sc["noise_mm"])
    for key, title in (("offset_removed", "Error in travel, constant offset removed"),
                       ("as_written", "Error of the output as written (only meaningful with a known position)")):
        st = sc[key]
        add("%s:" % title)
        add("    rms %.3f mm   95 %% within %.3f mm   worst %.3f mm   over 1 mm: %.2f %% of frames"
            % (st["rms_mm"], st["p95_mm"], st["max_mm"], st["over_1mm_pct"]))
    add("By condition (error in travel, offset removed):")
    add("    condition          frames   read %    rms mm   worst mm")
    for name, st in sc["by_condition"].items():
        if not st["frames"]:
            continue
        if "rms_mm" in st:
            add("    %-17s %6d   %6.1f   %7.3f   %7.3f" % (name, st["frames"], st["coverage_pct"], st["rms_mm"], st["max_mm"]))
        else:
            add("    %-17s %6d   %6.1f         -         -" % (name, st["frames"], st["coverage_pct"]))
    return "\n".join(L) + "\n"


def find_positions(path: str) -> str:
    """Accept a run folder or the positions.csv inside it."""
    if os.path.isdir(path):
        path = os.path.join(path, "positions.csv")
    if not os.path.isfile(path):
        raise ValueError("no positions.csv at %r" % path)
    return path
