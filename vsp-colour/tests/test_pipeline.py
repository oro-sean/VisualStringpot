import csv

import numpy as np
import pytest

from vsp_colour import cli, config, pipeline


TRAVEL = [0, 0, 0, 0, 0, 0, 5, 10, 15, 20, 20, 20, 20, 20, 20, 25, 30, 30, 30, 30, 30, 30, 22, 14, 7, 0, 0, 0]


def test_session_end_to_end(tmp_path, scene):
    n = len(TRAVEL)
    shades = [0.55 if i in (3, 12) else 1.0 for i in range(n)]
    ropes = [None] * n
    ropes[13] = scene.PATCH_X0 + 20 * scene.PX_PER_MM + 75          # over the right end at 20 mm
    extra = '''
[calibration]
known = [ { time = "2026-06-14 10:00:02", mm = 0.0 }, { time = "2026-06-14 10:00:18", mm = 30.0 } ]
hold_s = 4.0
'''
    p = scene.write_session(tmp_path, TRAVEL, shades=shades, ropes=ropes, extra=extra)
    assert cli.main(["run", str(p)]) == 0
    out = tmp_path / "out"
    rows = list(csv.DictReader(open(out / "positions.csv")))
    assert len(rows) == n
    pos = np.array([float(r["position_mm"]) for r in rows])
    err = pos - np.array(TRAVEL, float)
    assert np.abs(err).max() < 0.15, err
    q = [r["quality"] for r in rows]
    assert q[13] == "one_end"
    assert q.count("ok") >= n - 2
    rep = (out / "report.txt").read_text()
    assert "KNOWN POSITIONS" in rep and "offset" in rep
    for f in ("colours.json", "learn.jpg", "learn_check.jpg", "report.txt", "series.png"):
        assert (out / f).exists(), f
    assert len(list((out / "check").glob("*.jpg"))) >= 3


def test_learn_command(tmp_path, scene, capsys):
    p = scene.write_session(tmp_path, [0, 10, 20])
    assert cli.main(["learn", str(p)]) == 0
    s = capsys.readouterr().out
    assert "tilted" in s and "patch on the sample frame: ends at" in s


def test_config_problem_is_reported(tmp_path, capsys):
    p = tmp_path / "s.toml"
    p.write_text('[input]\nframes = "x/*.JPG"\n')
    assert cli.main(["run", str(p)]) == 1
    assert "config problem" in capsys.readouterr().err


def test_no_photos(tmp_path, scene, capsys):
    p = scene.write_session(tmp_path, [])
    assert cli.main(["run", str(p)]) == 1
    assert "no photos match" in capsys.readouterr().err


def test_parallel_workers_give_the_same_answer(tmp_path, scene):
    p = scene.write_session(tmp_path, [0, 8, 16, 24, 30, 30])
    cfg = config.load(p)
    a = pipeline.run(cfg, log=lambda *x: None)
    cfg.workers = 2
    b = pipeline.run(cfg, log=lambda *x: None)
    assert np.allclose(a.raw_mm, b.raw_mm, equal_nan=True)
