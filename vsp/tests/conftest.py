"""Shared fixtures.  One synthetic dock test is drawn and measured once for the whole test run."""
import os
import re
import shutil

import cv2
import numpy as np
import pytest

from vsp import pipeline, synth
from vsp.config import load_config

SCALE = 0.5


def drop_table(text, name):
    """Remove a [table] and everything in it from a TOML text."""
    out, skip = [], False
    for line in text.splitlines():
        if line.startswith("["):
            skip = line.strip() == "[%s]" % name
        if not skip:
            out.append(line)
    return "\n".join(out) + "\n"


def set_key(text, table, key, value):
    """Set key = value inside [table], adding the table or the key when missing."""
    lines = text.splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.strip() == "[%s]" % table), None)
    if start is None:
        return text.rstrip("\n") + "\n\n[%s]\n%s = %s\n" % (table, key, value)
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("[")), len(lines))
    for i in range(start + 1, end):
        if re.match(r"\s*%s\s*=" % re.escape(key), lines[i]):
            lines[i] = "%s = %s" % (key, value)
            return "\n".join(lines) + "\n"
    lines.insert(start + 1, "%s = %s" % (key, value))
    return "\n".join(lines) + "\n"


def variant_path(session, name, edit=None, reuse_detections=True):
    """Write a changed copy of a session's config next to it, with its own output folder.

    When the change does not touch what is detected, the detections of the session's first run are
    copied over, so the variant only repeats the arithmetic and takes a fraction of a second.
    """
    with open(session["config"]) as fh:
        text = fh.read()
    if edit is not None:
        text = edit(text)
    text = set_key(text, "output", "dir", '"out_%s"' % name)
    path = os.path.join(session["dir"], "config_%s.toml" % name)
    with open(path, "w") as fh:
        fh.write(text)
    done = os.path.join(session["dir"], "out", "detections.npz")
    if reuse_detections and os.path.isfile(done):
        os.makedirs(os.path.join(session["dir"], "out_%s" % name), exist_ok=True)
        shutil.copy(done, os.path.join(session["dir"], "out_%s" % name, "detections.npz"))
    return path


def variant(session, name, edit=None, reuse_detections=True):
    return load_config(variant_path(session, name, edit, reuse_detections))


def side_of(quad):
    """Mean side length of a four-cornered shape."""
    q = np.asarray(quad, dtype=np.float64)
    return float(np.mean([np.linalg.norm(q[(k + 1) % 4] - q[k]) for k in range(4)]))


@pytest.fixture(scope="session")
def scene():
    return synth.Scene(SCALE)


@pytest.fixture(scope="session")
def clean_frame(scene):
    """One frame in plain light with nothing in the way, and the travel it was drawn at."""
    meta = dict(s=20.0, gain=1.0, wb=0.0, shadow=None, glare=None, occ=None, droplets=False, shake=(0.0, 0.0))
    rgb = scene.render(0, meta)
    return dict(meta=meta, rgb=rgb, bgr=np.ascontiguousarray(rgb[..., ::-1]), gray=cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY),
                config=synth.session_config_text(scene, [meta], method="both"))


@pytest.fixture(scope="session")
def dock(tmp_path_factory):
    folder = str(tmp_path_factory.mktemp("dock"))
    info = synth.write_session(folder, schedule="dock", scale=SCALE, method="both")
    info["dir"] = folder
    return info


@pytest.fixture(scope="session")
def dock_result(dock):
    return pipeline.run_session(load_config(dock["config"]), use_cache=False)


@pytest.fixture(scope="session")
def dock_truth(dock):
    import json
    with open(dock["truth"]) as fh:
        return np.array([f["s"] for f in json.load(fh)["frames"]])


@pytest.fixture(scope="session")
def parked(tmp_path_factory):
    folder = str(tmp_path_factory.mktemp("parked"))
    info = synth.write_session(folder, schedule="parked", scale=SCALE, n=40, method="both")
    info["dir"] = folder
    return info
