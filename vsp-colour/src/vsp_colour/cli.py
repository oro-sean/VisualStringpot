"""Command line: vsp-colour init | learn | run."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .config import STARTER, ConfigError, load


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="vsp-colour", description="Mast gate travel from an orange stripe and a "
                                 "green patch, by colour segmentation.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init", help="write a starter config with every setting explained")
    p.add_argument("config")
    p.add_argument("--force", action="store_true", help="overwrite an existing file")
    p = sub.add_parser("learn", help="learn the colours and check the boxes on the sample frame (quick)")
    p.add_argument("config")
    p = sub.add_parser("run", help="measure every frame and write positions.csv, report.txt and pictures")
    p.add_argument("config")
    a = ap.parse_args(argv)

    if a.cmd == "init":
        path = Path(a.config)
        if path.exists() and not a.force:
            print(f"{path} already exists; use --force to overwrite it", file=sys.stderr)
            return 1
        path.write_text(STARTER)
        print(f"wrote {path}. Set the frames, the crop and the two boxes, then run: vsp-colour learn {path}")
        return 0

    try:
        cfg = load(a.config)
        from . import pipeline
        if a.cmd == "learn":
            pipeline.learn_step(cfg)
        else:
            pipeline.run(cfg)
    except ConfigError as e:
        print(f"config problem: {e}", file=sys.stderr)
        return 1
    return 0
