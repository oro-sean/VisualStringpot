"""The command line, called the way the vsp command calls it."""
import json
import os
import re

import cv2
import numpy as np
import pytest
from PIL import Image

from conftest import set_key, variant_path
from vsp import __version__
from vsp.cli import main

QUIET = ["--quiet", "--no-overlays", "--no-plot"]


def test_no_command_prints_help_and_version_prints_the_version(capsys):
    assert main([]) == 1 and "usage: vsp" in capsys.readouterr().out
    with pytest.raises(SystemExit) as stop:
        main(["--version"])
    assert stop.value.code == 0 and capsys.readouterr().out.strip() == "vsp " + __version__


def test_init_writes_a_starter_config_and_never_overwrites_one(tmp_path, capsys):
    path = tmp_path / "session.toml"
    assert main(["init", str(path)]) == 0 and 'frames = "frames/*.JPG"' in path.read_text()
    path.write_text("mine")
    assert main(["init", str(path)]) == 1 and path.read_text() == "mine"
    assert "already exists" in capsys.readouterr().err
    assert main(["init", str(path), "--force"]) == 0 and path.read_text() != "mine"


def test_the_marker_sheet_is_exact_and_its_markers_can_be_read(tmp_path, capsys):
    png = str(tmp_path / "markers.png")
    assert main(["markers", "-o", png, "--size-mm", "25", "--copies", "2"]) == 0
    assert "IDs 0, 1 at 25 mm, 2 of each, A4 paper" in capsys.readouterr().out
    page = Image.open(png)
    per_mm = page.info["dpi"][0] / 25.4
    assert page.size[0] / per_mm == pytest.approx(210.0, abs=0.1) and page.size[1] / per_mm == pytest.approx(297.0, abs=0.1)
    gray = np.array(page.convert("L"))
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA))
    assert sorted(ids.ravel().tolist()) == [0, 0, 1, 1]
    # the black square is 25 mm to the pixel: count the black pixels along a line through its top border
    quad = corners[0].reshape(4, 2) * 4.0
    black = gray[int(round(quad[:, 1].min())) + 30] < 128
    left = right = int(quad[:, 0].mean())
    while black[left - 1]:
        left -= 1
    while black[right + 1]:
        right += 1
    assert (right - left + 1) / per_mm == pytest.approx(25.0, abs=1e-6)


def test_the_marker_sheet_as_a_pdf_has_the_page_size_of_the_paper(tmp_path, capsys):
    pdf = tmp_path / "markers.pdf"
    assert main(["markers", "-o", str(pdf), "--paper", "letter"]) == 0
    data = pdf.read_bytes()
    assert data.startswith(b"%PDF")
    box = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([0-9.]+)\s+([0-9.]+)\s*\]", data)
    assert float(box.group(1)) == pytest.approx(612.0, abs=0.5) and float(box.group(2)) == pytest.approx(792.0, abs=0.5)
    capsys.readouterr()
    assert main(["markers", "-o", str(tmp_path / "markers.jpg")]) == 1
    assert ".pdf or .png" in capsys.readouterr().err
    assert main(["markers", "-o", str(pdf), "--ids", "77"]) == 1
    assert "has no marker with ID 77" in capsys.readouterr().err
    assert main(["markers", "-o", str(pdf), "--size-mm", "60", "--ids", "3", "4", "5"]) == 0
    out = capsys.readouterr().out
    assert "IDs 3, 4 at 60 mm, 1 of each" in out and "ID 5 did not fit on the page" in out


def test_run_then_score(dock, dock_result, tmp_path, capsys):
    cfg = variant_path(dock, "cli")
    folder = os.path.join(dock["dir"], "out_cli")
    assert main(["run", cfg, "--no-overlays", "--no-plot"]) == 0
    out = capsys.readouterr().out
    assert "PASS" in out and "positions.csv" in out and "detections reused" in out
    assert main(["score", folder, dock["truth"], "--json", str(tmp_path / "score.json")]) == 0
    assert "Scale error" in capsys.readouterr().out

    def refuse(constant):
        raise AssertionError("score.json holds %s, which is not JSON" % constant)
    sc = json.loads((tmp_path / "score.json").read_text(), parse_constant=refuse)
    assert sc["frames"] == 140 and sc["as_written"]["max_mm"] < 0.15
    assert main(["run", cfg] + QUIET) == 0
    assert capsys.readouterr().out.strip() == "Wrote " + os.path.join(folder, "positions.csv")


def test_run_ends_with_code_2_when_the_dock_test_fails_or_cannot_be_applied(dock, dock_result, capsys):
    stretched = "[%s]" % ", ".join("%.2f" % (1.1 * h) for h in dock["holds_mm"])
    cfg = variant_path(dock, "cli_fail", lambda t: set_key(t, "calibration", "holds_mm", stretched))
    assert main(["run", cfg, "--no-overlays", "--no-plot"]) == 2
    assert "FAIL" in capsys.readouterr().out
    cfg = variant_path(dock, "cli_three", lambda t: set_key(t, "calibration", "holds_mm", "[2.0, 11.0, 20.0]"))
    assert main(["run", cfg, "--no-overlays", "--no-plot"]) == 2
    assert "so the known positions were not applied" in capsys.readouterr().out


def test_problems_are_one_line_messages_not_tracebacks(dock, tmp_path, capsys):
    missing = str(tmp_path / "nothing.toml")
    assert main(["run", missing]) == 1
    assert capsys.readouterr().err.strip() == "vsp: config file %r does not exist" % missing
    empty = tmp_path / "empty.toml"
    empty.write_text('[input]\nframes = "none/*.JPG"\n[markers]\nsize_mm = 22\n')
    assert main(["run", str(empty)]) == 1
    assert capsys.readouterr().err.startswith("vsp: no frames match")
    assert main(["score", str(tmp_path), dock["truth"]]) == 1
    assert capsys.readouterr().err.startswith("vsp: no positions.csv")
    wrong = variant_path(dock, "cli_id", lambda t: set_key(t, "markers", "fixed_id", "9"), reuse_detections=False)
    assert main(["run", wrong] + QUIET) == 1
    assert capsys.readouterr().err.startswith("vsp: Marker fixed_id = 9 was not found")


def test_preview_draws_the_frame_with_what_was_found(dock, tmp_path, capsys):
    picture = str(tmp_path / "preview.jpg")
    assert main(["preview", dock["config"], "-o", picture]) == 0
    out = capsys.readouterr().out
    assert "Frame 1 of 140: G0010001.JPG, 1200 x 650 pixels" in out
    assert "id 0 (fixed)" in out and "id 1 (moving)" in out and "Tape: stripe 4" in out
    assert cv2.imread(picture).shape[1] == 1600                        # small frames are enlarged so labels can be read
    assert main(["preview", dock["config"], "--frame", "70", "-o", picture]) == 0
    assert "The tape boxes belong to frame 1 (G0010001.JPG)" in capsys.readouterr().out
    assert main(["preview", dock["config"], "--frame", "g0010140.jpg", "-o", picture]) == 0
    assert "Frame 140 of 140" in capsys.readouterr().out
    assert main(["preview", dock["config"], "--frame", "999"]) == 1
    assert main(["preview", dock["config"], "--frame", "G9.JPG"]) == 1
    err = capsys.readouterr().err
    assert "frame 999 is out of range" in err and "'G9.JPG' is not in the session" in err


def test_preview_still_draws_when_a_tape_box_is_wrong(dock, capsys):
    cfg = variant_path(dock, "pv", lambda t: set_key(t, "tape", "patch_box", "[20, 600, 120, 640]"), reuse_detections=False)
    assert main(["preview", cfg]) == 0
    assert "Tape setup on frame G0010001.JPG failed: the patch box does not hold" in capsys.readouterr().out
    assert os.path.isfile(os.path.join(dock["dir"], "out_pv", "preview.jpg"))


def test_synth_writes_a_session_and_selftest_measures_one(tmp_path, capsys):
    session = tmp_path / "session"
    assert main(["synth", str(session), "--schedule", "parked", "--frames", "8"]) == 0
    assert len(os.listdir(str(session / "frames"))) == 8 and "Next: vsp run" in capsys.readouterr().out
    kept = tmp_path / "kept"
    assert main(["selftest", "--keep", str(kept)]) == 0
    out = capsys.readouterr().out
    assert "Self-test passed (140 synthetic frames" in out and "FAIL" not in out
    assert os.path.isfile(str(kept / "out" / "positions.csv")) and os.path.isdir(str(kept / "out" / "overlays"))
