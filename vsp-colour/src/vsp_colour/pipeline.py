"""A whole session: learn the colours, measure every frame, build the series and write the outputs."""
from __future__ import annotations

import csv
import json
import math
import os
import time
from multiprocessing import get_context

import cv2
import numpy as np

from . import __version__
from .colours import Model, learn
from .config import Config
from .frames import Frame, list_frames, read_crop
from .measure import linear_lut, measure_frame
from .overlay import check_picture, learn_picture
from .series import Series, build

_W = {}
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def _init(model_dict, region, gamma):
    cv2.setNumThreads(1)
    _W["model"] = Model.from_dict(model_dict)
    _W["region"] = region
    _W["lut"] = linear_lut(gamma)


def _work(path):
    try:
        return measure_frame(read_crop(path, _W["region"]), _W["model"], _W["lut"])
    except OSError as e:
        return {"error": str(e)}


def learn_step(cfg: Config, log=print):
    frames = list_frames(cfg.frames_glob(), cfg.clock_offset_s)
    model, pics = learn(cfg, frames, log)
    out = cfg.output_dir()
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "colours.json", "w") as fh:
        json.dump(model.to_dict(), fh, indent=1)
    pic = learn_picture(pics["sample"], pics["labels"], model, cfg.region, (cfg.stripe.box, cfg.patch.box))
    cv2.imwrite(str(out / "learn.jpg"), pic, [cv2.IMWRITE_JPEG_QUALITY, 88])
    # what one frame gives, so the boxes can be checked before a long run
    rec = measure_frame(pics["sample"], model, linear_lut(cfg.gamma))
    cv2.imwrite(str(out / "learn_check.jpg"), check_picture(pics["sample"], model, rec, "sample frame"),
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    for name in ("stripe", "patch"):
        L, R = rec[f"{name}_L"], rec[f"{name}_R"]
        if rec[f"{name}_found"] and math.isfinite(L) and math.isfinite(R):
            log(f"{name} on the sample frame: ends at {L:.2f} and {R:.2f}, length {R - L:.2f} px (levelled)")
        else:
            log(f"{name} on the sample frame: NOT measured; check {name}.box and learn_check.jpg")
    log(f"wrote {out / 'learn.jpg'} and {out / 'learn_check.jpg'}")
    return frames, model


def measure_all(cfg: Config, frames: list[Frame], model: Model, log=print) -> list[dict]:
    paths = [f.path for f in frames]
    workers = cfg.workers or os.cpu_count() or 1
    t0 = time.time()
    recs = []
    if workers == 1:
        _init(model.to_dict(), cfg.region, cfg.gamma)
        it = map(_work, paths)
    else:
        # one thread per worker process; the workers already use every core
        saved = {k: os.environ.get(k) for k in THREAD_VARS}
        os.environ.update({k: "1" for k in THREAD_VARS})
        try:
            pool = get_context("spawn").Pool(workers, _init, (model.to_dict(), cfg.region, cfg.gamma))
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        it = pool.imap(_work, paths, chunksize=8)
    for i, r in enumerate(it, 1):
        recs.append(r)
        if i % 500 == 0 or i == len(paths):
            log(f"measured {i} of {len(paths)} frames ({time.time() - t0:.0f} s)")
    if workers != 1:
        pool.close()
        pool.join()
    return recs


COLUMNS = ["file", "time", "quality", "position_mm", "raw_mm", "offset_px", "patch_centre_px", "stripe_centre_px",
           "patch_length_px", "stripe_length_px", "patch_L", "patch_R", "stripe_L", "stripe_R"]


def _f(v, nd=4):
    return "" if v is None or not math.isfinite(v) else f"{v:.{nd}f}"


def write_csv(path, s: Series, recs):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        for i in range(len(s.files)):
            r = recs[i] or {}
            w.writerow([os.path.basename(s.files[i]), s.time[i].isoformat(sep=" ", timespec="milliseconds"),
                        s.quality[i], _f(s.position_mm[i]), _f(s.raw_mm[i]), _f(s.u_px[i], 3),
                        _f(s.patch_c[i], 3), _f(s.stripe_c[i], 3), _f(s.patch_w[i], 3), _f(s.stripe_w[i], 3),
                        _f(r.get("patch_L", float("nan")), 3), _f(r.get("patch_R", float("nan")), 3),
                        _f(r.get("stripe_L", float("nan")), 3), _f(r.get("stripe_R", float("nan")), 3)])


def report(cfg: Config, s: Series, model: Model, n_err: int) -> str:
    i = s.info
    n = len(s.files)
    q = {k: s.quality.count(k) for k in ("ok", "one_end", "no_stripe", "spike", "filled", "length_off", "missing")}
    pos = s.position_mm[np.isfinite(s.position_mm)]
    lines = [
        f"vsp-colour {__version__}",
        f"frames      {n}  ({s.time[0]} to {s.time[-1]})" if n else "frames      0",
        f"stripe      tilted {model.angle_deg:+.2f} deg, length {i.get('stripe_len_px', float('nan')):.2f} px, "
        f"both ends {i['stripe_ok']}, one end {i['stripe_one_end']}, not seen {i['stripe_assumed']}",
        f"patch       both ends {i['patch_ok']}, one end {i['patch_one_end']}, length off {i['patch_length_off']}, "
        f"not seen {i['patch_missing']}",
    ]
    if "patch_len_fit" in i:
        b, a = i["patch_len_fit"]
        lines.append(f"            length {i['patch_len_px_at_stripe_centre']:.2f} px at the stripe's centre, "
                     f"changing {b * 100:+.3f} px per 100 px along the stripe")
    lines += [
        f"ruler       {cfg.ruler}: {i['mm_per_px_at_stripe_centre']:.5f} mm per px at the stripe's centre",
        "quality     " + ", ".join(f"{k} {v}" for k, v in q.items() if v),
        f"unreadable  {n_err} files" if n_err else "unreadable  none",
    ]
    if len(pos):
        lines.append(f"position    {pos.min():.2f} to {pos.max():.2f} mm")
    lines.append("")
    cal = i["calibration"]
    if cal["rows"]:
        lines.append("KNOWN POSITIONS")
        lines.append("  time                   known  measured   error  frames  spread")
        for r in cal["rows"]:
            lines.append(f"  {r['time']:<21} {r['known']:7.2f}  {r['measured']:8.2f}  {r['error']:+6.2f}  "
                         f"{r['frames']:6d}  {r['spread']:6.2f}")
        fg = cal["fitted_gain"]
        if math.isfinite(fg):
            lines.append(f"  the known positions ask for a scale {100 * (fg - 1):+.2f} % from the ruler's"
                         + ("; applied" if cfg.fit_gain else "; not applied (calibration.fit_gain = false)"))
        lines.append(f"  offset {i['offset_mm']:+.3f} mm, gain {i['gain']:.5f}")
    else:
        lines.append(f"No known positions: position_mm is the patch's centre from the stripe's centre"
                     f"{'' if cfg.offset_mm is None else ' plus offset_mm'}.")
    return "\n".join(lines) + "\n"


def plot(path, s: Series):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    fig, ax = plt.subplots(figsize=(12, 4.5), dpi=110)
    ax.plot(s.time, s.raw_mm, ".", ms=2, color="#bbbbbb", label="each frame")
    ax.plot(s.time, s.position_mm, "-", lw=1, color="#1f5fa8", label="cleaned")
    for r in s.info["calibration"]["rows"]:
        ax.axhline(r["known"], ls="--", lw=0.7, color="#c0392b")
    ax.set_ylabel("position (mm)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", frameon=False)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def run(cfg: Config, log=print) -> Series:
    frames, model = learn_step(cfg, log)
    out = cfg.output_dir()
    recs = measure_all(cfg, frames, model, log)
    n_err = sum(1 for r in recs if "error" in r)
    for f, r in zip(frames, recs):
        if "error" in r:
            log(f"skipped: {r['error']}")
    recs = [None if "error" in r else r for r in recs]
    s = build(cfg, [f.time for f in frames], [f.path for f in frames], recs)
    write_csv(out / "positions.csv", s, recs)
    rep = report(cfg, s, model, n_err)
    (out / "report.txt").write_text(rep)
    plot(out / "series.png", s)
    # check pictures: every check_every frames, plus every frame that was not read cleanly, up to 40 of those
    chk = out / "check"
    chk.mkdir(exist_ok=True)
    picks = set(range(0, len(frames), max(1, cfg.check_every)))
    picks |= set([k for k, q in enumerate(s.quality) if q in ("missing", "length_off", "spike")][:40])
    for k in sorted(picks):
        if recs[k] is None:
            continue
        crop = read_crop(frames[k].path, cfg.region)
        title = (f"{os.path.basename(frames[k].path)}  {s.time[k]:%H:%M:%S}  {s.quality[k]}  "
                 f"{s.position_mm[k]:.2f} mm" if math.isfinite(s.position_mm[k]) else
                 f"{os.path.basename(frames[k].path)}  {s.quality[k]}")
        pic = check_picture(crop, model, recs[k], title)
        cv2.imwrite(str(chk / (os.path.splitext(os.path.basename(frames[k].path))[0] + ".jpg")), pic,
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
    log("")
    log(rep)
    log(f"wrote {out / 'positions.csv'}, report.txt, series.png and {len(picks)} check pictures")
    return s
