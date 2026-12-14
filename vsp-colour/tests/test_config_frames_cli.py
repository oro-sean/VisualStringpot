import os
from datetime import datetime

import numpy as np
import pytest

from vsp_colour import cli, config, frames


def test_starter_config_loads(tmp_path):
    p = tmp_path / "s.toml"
    assert cli.main(["init", str(p)]) == 0
    cfg = config.load(p)
    assert cfg.ruler == "patch" and cfg.patch.length_mm == 34.0
    assert cli.main(["init", str(p)]) == 1           # will not overwrite


@pytest.mark.parametrize("change, msg", [
    (lambda d: d["patch"].pop("length_mm"), "patch.length_mm"),
    (lambda d: d["patch"].update(box=[0, 0, 10, 10]), "inside region.crop"),
    (lambda d: d["stripe"].update(box=[50, 50, 40, 60]), "x1 > x0"),
    (lambda d: d.pop("region"), r"\[region\]"),
    (lambda d: d.setdefault("measure", {}).update(ruler="tape"), "measure.ruler"),
    (lambda d: d.setdefault("filter", {}).update(spike_window=4), "odd"),
])
def test_config_errors(change, msg):
    d = {"input": {"frames": "x/*.JPG"}, "region": {"crop": [100, 100, 900, 900]},
         "stripe": {"box": [200, 200, 500, 260], "length_mm": 87}, "patch": {"box": [200, 400, 300, 480], "length_mm": 34}}
    change(d)
    with pytest.raises(config.ConfigError, match=msg):
        config.from_dict(d)


def test_bad_toml(tmp_path):
    p = tmp_path / "bad.toml"
    p.write_text("[input\nframes=")
    with pytest.raises(config.ConfigError, match="not valid TOML"):
        config.load(p)


def test_frames_sorted_by_exif_time_and_other_files_skipped(tmp_path, scene):
    img = np.zeros((40, 60, 3), np.uint8)
    scene.save(tmp_path / "b.JPG", img, datetime(2026, 1, 1, 10, 0, 5))
    scene.save(tmp_path / "a.JPG", img, datetime(2026, 1, 1, 10, 0, 9))
    (tmp_path / "notes.txt").write_text("hello")
    (tmp_path / "c.JPG").write_bytes(b"not a picture")
    os.utime(tmp_path / "c.JPG", (0, 1_000_000_000))
    fr = frames.list_frames(str(tmp_path / "*"), clock_offset_s=2.0)
    assert [os.path.basename(f.path) for f in fr] == ["c.JPG", "b.JPG", "a.JPG"]
    assert fr[1].time == datetime(2026, 1, 1, 10, 0, 3) and fr[1].time_source == "exif"
    assert fr[0].time_source == "file"
    with pytest.raises(OSError):
        frames.read_crop(fr[0].path, (0, 0, 10, 10))
    with pytest.raises(OSError, match="smaller than region.crop"):
        frames.read_crop(fr[1].path, (0, 0, 100, 10))
