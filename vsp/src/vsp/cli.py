"""The vsp command line."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time

from . import __version__


def _progress(label):
    """A progress printer: one line updated in place on a terminal, a few plain lines otherwise."""
    state = dict(last=0.0, tenth=-1)
    tty = sys.stderr.isatty()

    def tick(done, total):
        now = time.time()
        if tty:
            if now - state["last"] > 0.2 or done == total:
                state["last"] = now
                sys.stderr.write("\r%s %d of %d" % (label, done, total))
                if done == total:
                    sys.stderr.write("\n")
                sys.stderr.flush()
        else:
            tenth = int(10 * done / max(total, 1))
            if tenth != state["tenth"]:
                state["tenth"] = tenth
                sys.stderr.write("%s %d of %d\n" % (label, done, total))
                sys.stderr.flush()
    return tick


def cmd_init(args):
    from .config import TEMPLATE
    if os.path.exists(args.path) and not args.force:
        print("%s already exists. Use --force to overwrite it." % args.path, file=sys.stderr)
        return 1
    with open(args.path, "w") as fh:
        fh.write(TEMPLATE)
    print("Wrote %s. Edit it, then run: vsp preview %s" % (args.path, args.path))
    return 0


def cmd_markers(args):
    from .sheet import make_sheet
    info = make_sheet(args.out, ids=args.ids, size_mm=args.size_mm, dictionary=args.dictionary, copies=args.copies,
                      paper=args.paper)
    print("Wrote %s: IDs %s at %g mm, %d of each, %s paper. Print at 100 %% and check the 100 mm bar."
          % (info["path"], ", ".join(str(i) for i in info["ids"]), info["size_mm"], info["copies"], info["paper"].upper()))
    if info["left_out"]:
        rest = " ".join(str(i) for i in info["left_out"])
        print("%s %s did not fit on the page. For a second sheet: vsp markers --ids %s --size-mm %g -o more.pdf"
              % ("ID" if len(info["left_out"]) == 1 else "IDs", rest.replace(" ", ", "), rest, info["size_mm"]))
    return 0


def cmd_preview(args):
    import cv2
    import numpy as np
    from . import overlay, pipeline, tape
    from .config import load_config
    from .markers import MarkerFinder, refine_quad
    cfg = load_config(args.config)
    source = pipeline.open_source(cfg)
    if args.frame is not None:
        try:
            idx = int(args.frame) - 1
        except ValueError:
            names = [f.name.lower() for f in source.frames]
            if args.frame.lower() not in names:
                print("Frame %r is not in the session." % args.frame, file=sys.stderr)
                return 1
            idx = names.index(args.frame.lower())
    else:
        idx = pipeline.sample_frame_index(cfg, source) if cfg.tape is not None else 0
    if not 0 <= idx < len(source):
        print("The session has %d frames; frame %s is out of range." % (len(source), args.frame), file=sys.stderr)
        return 1
    fr = source.frames[idx]
    img = source.read(fr)
    if img is None:
        print("Frame %s could not be read." % fr.name, file=sys.stderr)
        return 1
    print("Frame %d of %d: %s, %d x %d pixels" % (idx + 1, len(source), fr.name, img.shape[1], img.shape[0]))
    found = {}
    if cfg.markers is not None:
        m = cfg.markers
        finder = MarkerFinder(m.dictionary, (m.fixed_id, m.moving_id), gamma=cfg.measure.gamma, search=m.search)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ox, oy = (0, 0) if m.search is None else (int(m.search[0]), int(m.search[1]))
        view = gray if m.search is None else gray[int(m.search[1]):int(m.search[3]), int(m.search[0]):int(m.search[2])]
        corners, ids, _ = finder._detector.detectMarkers(view)
        if ids is not None:
            for quad, mid in zip(corners, ids.ravel()):
                q = quad.reshape(4, 2).astype(np.float64) + np.array([ox, oy], dtype=np.float64)
                r = refine_quad(gray, q, finder.lut, finder.cells)
                found[int(mid)] = q if r is None else r[0]
        if found:
            parts = []
            for mid in sorted(found):
                side = float(np.mean([np.linalg.norm(found[mid][(k + 1) % 4] - found[mid][k]) for k in range(4)]))
                role = " (fixed)" if mid == m.fixed_id else (" (moving)" if mid == m.moving_id else "")
                parts.append("id %d%s %.0f px" % (mid, role, side))
            print("Markers of dictionary %s found: %s" % (m.dictionary, ", ".join(parts)))
        else:
            print("No marker of dictionary %s was found on this frame." % m.dictionary)
        for name, mid in (("fixed_id", m.fixed_id), ("moving_id", m.moving_id)):
            if mid not in found:
                print("  %s = %d is not on this frame." % (name, mid))
    setup, tape_found, err = None, None, None
    if cfg.tape is not None:
        sample = pipeline.sample_frame_index(cfg, source)
        try:
            setup = pipeline.make_tape_setup(cfg, source)
        except pipeline.SessionError as exc:
            err = str(exc)
            print(err)
        if setup is not None:
            tape_found = setup.sample if idx == sample else tape.find_tape(img, setup)
            if idx != sample:
                print("The tape boxes belong to frame %d (%s); on this frame the tape is looked for with the colours "
                      "learned there." % (sample + 1, source.frames[sample].name))
            parts = []
            for name in ("stripe", "patch"):
                v = tape_found[name]
                if v is None:
                    parts.append("%s not found" % name)
                else:
                    size = overlay.tape_size(v)
                    parts.append("%s %.0f x %.0f px" % (name, size[0], size[1]))
            print("Tape: %s; the picture is turned %.1f deg to level the stripe." % (", ".join(parts), setup.tilt_deg))
    out = args.out or os.path.join(cfg.out_dir, "preview.jpg")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    cv2.imwrite(out, overlay.draw_preview(img, cfg, found, setup, tape_found, err), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("Wrote %s. Grid numbers are pixels of the full frame, ready to type into the config." % out)
    return 0


def cmd_run(args):
    from . import pipeline, report
    from .config import load_config
    cfg = load_config(args.config)
    res = pipeline.run_session(cfg, progress=None if args.quiet else _progress("Reading frames:"), use_cache=not args.fresh)
    out = report.write_outputs(res, overlays=not args.no_overlays, plot=not args.no_plot)
    if not args.quiet:
        print(out["text"])
    else:
        print("Wrote %s" % os.path.join(out["dir"], "positions.csv"))
    cal = res.calibration
    if not cal.applied:
        return 2
    if cal.passed is False:
        return 2
    return 0


def cmd_synth(args):
    from . import synth
    info = synth.write_session(args.outdir, schedule=args.schedule, scale=args.scale, n=args.frames, method=args.method,
                               interval_s=args.interval, progress=_progress("Drawing frames:"))
    print("Wrote %d frames to %s, with %s and %s." % (info["n"], info["frames_dir"], os.path.basename(info["truth"]),
                                                    os.path.basename(info["config"])))
    print("Next: vsp run %s   then   vsp score %s %s" % (info["config"], os.path.join(args.outdir, "out"), info["truth"]))
    return 0


def cmd_score(args):
    from . import score
    sc = score.score_run(score.find_positions(args.run), args.truth)
    print(score.score_text(sc))
    if args.json:
        from .report import plain
        with open(args.json, "w") as fh:
            json.dump(plain(sc), fh, indent=1, allow_nan=False)
    return 0


def cmd_selftest(args):
    """Draw a short dock test, measure it, and compare with the truth.  Proves the installation works."""
    from . import pipeline, report, score, synth
    from .config import load_config
    folder = args.keep or tempfile.mkdtemp(prefix="vsp_selftest_")
    try:
        info = synth.write_session(folder, schedule="dock", scale=args.scale, method="both",
                                   progress=_progress("Drawing frames:"))
        cfg = load_config(info["config"])
        res = pipeline.run_session(cfg, progress=_progress("Reading frames:"), use_cache=False)
        report.write_outputs(res, overlays=bool(args.keep), plot=bool(args.keep))
        sc = score.score_run(os.path.join(cfg.out_dir, "positions.csv"), info["truth"])
        cal = res.calibration
        checks = [
            ("every hold found", len(res.holds) == len(info["holds_mm"]), "%d of %d" % (len(res.holds), len(info["holds_mm"]))),
            ("every known position within 0.3 mm", bool(cal.applied and cal.worst_error is not None and cal.worst_error <= 0.3),
             "worst %.3f mm" % (cal.worst_error if cal.worst_error is not None else float("nan"))),
            ("scale within 0.5 %", abs(sc["scale_error_pct"]) <= 0.5, "%+.3f %%" % sc["scale_error_pct"]),
            ("frames read", sc["coverage_pct"] >= 97.0, "%.1f %%" % sc["coverage_pct"]),
            ("error against the true travel", sc["as_written"]["rms_mm"] <= 0.1 and sc["as_written"]["max_mm"] <= 0.5,
             "rms %.3f mm, worst %.3f mm" % (sc["as_written"]["rms_mm"], sc["as_written"]["max_mm"])),
        ]
        ok = True
        for name, passed, detail in checks:
            ok &= bool(passed)
            print("  %-4s %-38s %s" % ("ok" if passed else "FAIL", name, detail))
        print("Self-test %s (%d synthetic frames, vsp %s)." % ("passed" if ok else "FAILED", sc["frames"], __version__))
        if args.keep:
            print("Kept in %s" % folder)
        return 0 if ok else 1
    finally:
        if not args.keep:
            shutil.rmtree(folder, ignore_errors=True)


def build_parser():
    p = argparse.ArgumentParser(prog="vsp", description="Mast gate position from a deck camera, one frame at a time.")
    p.add_argument("--version", action="version", version="vsp " + __version__)
    sub = p.add_subparsers(dest="command", metavar="command")

    a = sub.add_parser("init", help="write a starter config file")
    a.add_argument("path", nargs="?", default="vsp.toml")
    a.add_argument("--force", action="store_true", help="overwrite an existing file")
    a.set_defaults(func=cmd_init)

    a = sub.add_parser("markers", help="write a printable sheet of markers")
    a.add_argument("-o", "--out", default="markers.pdf", help="file to write, .pdf or .png (default markers.pdf)")
    a.add_argument("--size-mm", type=float, default=22.0, help="side of the black square in mm (default 22)")
    a.add_argument("--ids", type=int, nargs="+", default=[0, 1], help="marker IDs, fixed first (default 0 1)")
    a.add_argument("--dictionary", default="4x4_50")
    a.add_argument("--copies", type=int, default=3, help="copies of each marker (default 3)")
    a.add_argument("--paper", default="a4", choices=["a4", "letter"])
    a.set_defaults(func=cmd_markers)

    a = sub.add_parser("preview", help="draw one frame with a pixel grid, the config's boxes and what is found on it")
    a.add_argument("config")
    a.add_argument("--frame", help="frame number (1 = first) or file name; default is the tape sample frame")
    a.add_argument("-o", "--out", help="picture to write (default preview.jpg in the output folder)")
    a.set_defaults(func=cmd_preview)

    a = sub.add_parser("run", help="measure a session and write the results")
    a.add_argument("config")
    a.add_argument("--fresh", action="store_true", help="detect again instead of reusing the last run's detections")
    a.add_argument("--no-overlays", action="store_true", help="do not write check pictures")
    a.add_argument("--no-plot", action="store_true", help="do not write series.png")
    a.add_argument("--quiet", action="store_true", help="no progress and no report on screen")
    a.set_defaults(func=cmd_run)

    a = sub.add_parser("synth", help="draw a synthetic session with a known answer")
    a.add_argument("outdir")
    a.add_argument("--schedule", default="dock", choices=["dock", "bench", "parked"],
                   help="dock: a short dock test; bench: the long benchmark; parked: a mast that hardly moves")
    a.add_argument("--scale", type=float, default=0.5, help="picture scale; 1 is 2400 x 1300 pixels (default 0.5)")
    a.add_argument("--frames", type=int, help="number of frames (bench and parked only)")
    a.add_argument("--method", default="both", choices=["both", "markers", "tape"], help="what the written config measures from")
    a.add_argument("--interval", type=float, default=1.0, help="seconds between frames (dock only)")
    a.set_defaults(func=cmd_synth)

    a = sub.add_parser("score", help="compare a run on synthetic frames with the truth")
    a.add_argument("run", help="the run's output folder, or its positions.csv")
    a.add_argument("truth", help="truth.json written by vsp synth")
    a.add_argument("--json", help="also write the numbers to this file")
    a.set_defaults(func=cmd_score)

    a = sub.add_parser("selftest", help="draw, measure and score a short synthetic dock test")
    a.add_argument("--scale", type=float, default=0.5)
    a.add_argument("--keep", metavar="DIR", help="keep the frames and results in this folder")
    a.set_defaults(func=cmd_selftest)
    return p


def main(argv=None):
    from .calibrate import CalibrationError
    from .config import ConfigError
    from .frames import FrameError
    from .pipeline import SessionError
    from .tape import TapeError
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 1
    try:
        return int(args.func(args) or 0)
    except (ConfigError, FrameError, SessionError, CalibrationError, TapeError, ValueError) as exc:
        print("vsp: %s" % exc, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("vsp: stopped.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
