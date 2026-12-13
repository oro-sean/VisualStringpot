import datetime as dt
import math
import os
import re

import pytest

from vsp.config import TEMPLATE, ConfigError, load_config

BASE = """
[input]
frames = "frames/*.JPG"

[markers]
size_mm = 22.0
"""

TAPE = """
[tape]
stripe_box = [1150, 750, 1960, 910]
patch_box = [650, 290, 930, 470]
search = [350, 210, 2130, 1200]
patch_width_mm = 34.0
"""


def load(tmp_path, text, name="session.toml"):
    path = tmp_path / name
    path.write_text(text)
    return load_config(str(path))


def test_the_starter_config_loads_as_it_is(tmp_path):
    cfg = load(tmp_path, TEMPLATE)
    assert cfg.input.frames == "frames/*.JPG" and cfg.markers.size_mm == 22.0 and cfg.tape is None
    assert (cfg.markers.fixed_id, cfg.markers.moving_id, cfg.markers.dictionary) == (0, 1, "4x4_50")
    assert cfg.clean.enabled and cfg.clean.spike_mm == 0.3 and cfg.clean.max_gap == 5 and cfg.clean.max_step_mm == 0.5
    assert cfg.calibration.holds_mm is None and not cfg.calibration.points and cfg.calibration.tolerance_mm == 1.0


def test_every_setting_shown_in_the_starter_config_is_a_real_setting(tmp_path):
    # switch on every commented-out setting; a misspelt name in the template would be refused as unknown
    lines = []
    for line in TEMPLATE.split("# Or name each known position yourself")[0].splitlines():
        m = re.match(r"^# (\[[a-z]+\]|[a-z_]+ = .*)$", line)
        lines.append(m.group(1) if m else line)
    cfg = load(tmp_path, "\n".join(lines))
    assert cfg.tape.patch_width_mm == 34.0 and cfg.tape.stripe_length_mm == 87.0 and cfg.tape.sample_frame == 1
    assert cfg.input.every_s == 0.5 and cfg.input.interval_s == 0.5 and cfg.input.start_time == "2026-06-01 10:00:00"
    assert cfg.markers.search == [0.0, 0.0, 4000.0, 3000.0] and cfg.markers.axis_deg == 0.0
    assert cfg.measure.prefer == "markers" and cfg.measure.gamma == 2.2 and cfg.measure.invert is False
    assert cfg.calibration.holds_mm == [0.0, 10.0, 20.0, 30.0, 40.0, 30.0, 20.0, 10.0, 0.0]
    assert cfg.calibration.gain == 1.0 and cfg.calibration.fit_gain is False and cfg.calibration.min_hold_s == 5.0


def test_known_positions_can_be_named_one_by_one(tmp_path):
    text = TEMPLATE.replace("# [[calibration.point]]\n# mm = 0.0\n# start = \"10:02:05\"\n# end = \"10:02:15\"",
                            "[[calibration.point]]\nmm = 0.0\nstart = \"10:02:05\"\nend = 10:02:15\n"
                            "[[calibration.point]]\nmm = 25.0\nstart = \"G0010200.JPG\"\nend = 215.5\n")
    cfg = load(tmp_path, text)
    a, b = cfg.calibration.points
    assert (a.mm, a.start, a.end) == (0.0, "10:02:05", dt.time(10, 2, 15))      # quoted or bare, both are times
    assert (b.mm, b.start, b.end) == (25.0, "G0010200.JPG", 215.5)


def test_paths_are_taken_from_the_folder_of_the_config(tmp_path):
    (tmp_path / "day1").mkdir()
    cfg = load(tmp_path / "day1", BASE + '\n[output]\ndir = "results"\n')
    assert cfg.resolve(cfg.input.frames) == os.path.join(str(tmp_path), "day1", "frames", "*.JPG")
    assert cfg.out_dir == os.path.join(str(tmp_path), "day1", "results")
    assert cfg.resolve("/somewhere/else") == "/somewhere/else"


def test_tape_only_and_both(tmp_path):
    cfg = load(tmp_path, '[input]\nvideo = "GX010001.MP4"\n' + TAPE + '\n[measure]\nprefer = "tape"\n')
    assert cfg.markers is None and cfg.input.video == "GX010001.MP4" and cfg.measure.prefer == "tape"
    assert cfg.tape.stripe_box == [1150.0, 750.0, 1960.0, 910.0]
    assert load(tmp_path, BASE + TAPE).tape is not None


def test_holds_may_be_skipped_with_nan(tmp_path):
    cfg = load(tmp_path, BASE + "\n[calibration]\nholds_mm = [0.0, nan, 20]\n")
    assert cfg.calibration.holds_mm[0] == 0.0 and math.isnan(cfg.calibration.holds_mm[1]) and cfg.calibration.holds_mm[2] == 20.0


@pytest.mark.parametrize("text,says", [
    ("[markers]\nsize_mm = 22\n", r"needs an \[input\] table"),
    ('[input]\nframes = "a"\nvideo = "b"\n[markers]\nsize_mm = 22\n', "exactly one of frames"),
    ('[input]\nframes = "a"\n', r"needs a \[markers\] table, a \[tape\] table, or both"),
    (BASE.replace("size_mm = 22.0", ""), r"\[markers\] needs size_mm"),
    (BASE.replace("size_mm = 22.0", 'size_mm = "22"'), r"size_mm in \[markers\] must be a number"),
    (BASE.replace("size_mm = 22.0", "size_mm = true"), r"size_mm in \[markers\] must be a number"),
    (BASE.replace("size_mm = 22.0", "size_mm = 0.2"), "must be at least 1"),
    (BASE + "fixd_id = 3\n", r"unknown setting 'fixd_id' in \[markers\]; did you mean 'fixed_id'\?"),
    (BASE + "moving_id = 0\n", "must be two different markers"),
    (BASE + 'dictionary = "7x7_50"\n', r"dictionary in \[markers\] must be one of"),
    (BASE + "search = [10, 10, 5, 50]\n", "x1 greater than x0"),
    (BASE + "search = [10, 10, 50]\n", "must be four numbers"),
    (BASE + TAPE.replace("patch_width_mm = 34.0", ""), r"\[tape\] needs patch_width_mm"),
    (BASE + TAPE + "sample_frame = 0\n", r"sample_frame in \[tape\] must be at least 1"),
    (BASE + "\n[clean]\nwindow = 7\n", r"unknown setting 'window' in \[clean\]"),
    (BASE + "\n[clean]\nmax_gap = 2.5\n", "must be a whole number"),
    (BASE + "\n[clean]\nenabled = 1\n", "must be true or false"),
    (BASE + '\n[measure]\nprefer = "both"\n', 'must be "markers" or "tape"'),
    (BASE + "\n[measure]\ngamma = 5\n", "must be at most 3"),
    (BASE + "\n[calibration]\nholds_mm = []\n", "must be a list of positions"),
    (BASE + "\n[calibration]\nholds_mm = [nan, nan]\n", "at least one position that is not nan"),
    (BASE + "\n[calibration]\nfit_gain = true\ngain = 1.01\n", "both fit_gain = true and a gain"),
    (BASE + "\n[calibration]\nholds_mm = [0.0, 10.0]\n[[calibration.point]]\nmm = 0\nstart = 0\nend = 5\n", "use one or the other"),
    (BASE + "\n[[calibration.point]]\nmm = 0\nstart = 0\n", "number 1 needs end"),
    (BASE + "\n[[calibration.point]]\nmm = 0\nstart = true\nend = 4\n", "must be a time, a file name or seconds"),
    (BASE + "\n[colours]\nstripe = 1\n", "unknown setting 'colours' in"),
    ("[input\nframes = 3", "is not valid TOML"),
])
def test_mistakes_are_reported_in_words(tmp_path, text, says):
    with pytest.raises(ConfigError, match=says):
        load(tmp_path, text)


def test_a_missing_config_file_is_reported(tmp_path):
    with pytest.raises(ConfigError, match="does not exist"):
        load_config(str(tmp_path / "nothing.toml"))


def test_the_example_configs_load():
    folder = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples")
    dock = load_config(os.path.join(folder, "dock_test.toml"))
    assert dock.markers is not None and dock.tape is not None
    assert dock.calibration.holds_mm == [0.0, 10.0, 20.0, 30.0, 40.0, 30.0, 20.0, 10.0, 0.0]
    sail = load_config(os.path.join(folder, "sailing_session.toml"))
    assert sail.tape is None and sail.input.clock_offset_s == -2.5
    assert [(p.mm, p.start, p.end) for p in sail.calibration.points] == [(20.0, "10:02:05", "10:02:15")]
