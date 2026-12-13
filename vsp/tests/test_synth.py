import json
import os

import numpy as np
import pytest

from vsp import synth
from vsp.config import load_config
from vsp.frames import exif_time


def test_scene_geometry_matches_the_design(scene):
    rep = scene.geometry_report()
    assert (scene.W, scene.H) == (1200, 650)
    assert abs(rep["stripe_px_len"] - 410.0) < 1.0
    # the arm is further from the camera than the deck targets, so one scale cannot serve both
    assert 1.08 < rep["range_ratio"] < 1.25
    a = scene.project(scene.arm_local_to_world(0, 0, 0.0))
    b = scene.project(scene.arm_local_to_world(0, 0, 40.0))
    assert b[0] - a[0] > 100 and abs(b[1] - a[1]) < 30          # travel runs to the right in the picture


def test_dock_schedule_holds_each_position_out_and_back(scene):
    metas, holds = synth.dock_schedule(scene)
    assert holds == [2.0, 11.0, 20.0, 29.0, 38.0, 29.0, 20.0, 11.0, 2.0]
    assert len(metas) == 9 * 12 + 8 * 4
    s = np.array([m["s"] for m in metas])
    for j, h in enumerate(holds):
        assert np.abs(s[16 * j:16 * j + 12] - h).max() < 0.1
    assert len({m["file"] for m in metas}) == len(metas)
    assert metas[0]["ts"] == "2022:04:06 16:19:31" and metas[1]["ts"] == "2022:04:06 16:19:32"


def test_schedules_are_repeatable(scene):
    assert synth.bench_schedule(scene, 300) == synth.bench_schedule(scene, 300)
    assert synth.dock_schedule(scene)[0] == synth.dock_schedule(scene)[0]
    assert synth.parked_schedule(scene, 30) == synth.parked_schedule(scene, 30)


def test_half_second_frames_carry_subseconds(scene):
    metas, _ = synth.dock_schedule(scene, interval_s=0.5)
    assert len(metas) == 9 * 24 + 8 * 8
    assert (metas[1]["ts"], metas[1]["subsec"]) == ("2022:04:06 16:19:31", "500")
    assert (metas[2]["ts"], metas[2]["subsec"]) == ("2022:04:06 16:19:32", "000")


def test_render_is_repeatable_and_a_saved_frame_carries_its_time(scene, tmp_path):
    metas, _ = synth.dock_schedule(scene, interval_s=0.5)
    a = scene.render(1, metas[1])
    b = scene.render(1, metas[1])
    assert a.dtype == np.uint8 and a.shape == (650, 1200, 3) and np.array_equal(a, b)
    path = str(tmp_path / metas[1]["file"])
    synth.save_frame(a, path, metas[1]["ts"], metas[1]["subsec"])
    when, has_subseconds = exif_time(path)
    assert has_subseconds and when.strftime("%Y-%m-%d %H:%M:%S.%f") == "2022-04-06 16:19:31.500000"


def test_write_session_writes_frames_truth_and_a_config_that_loads(parked):
    names = sorted(os.listdir(parked["frames_dir"]))
    assert len(names) == 40 == parked["n"]
    with open(parked["truth"]) as fh:
        truth = json.load(fh)
    assert [f["file"] for f in truth["frames"]] == names
    assert truth["geometry"]["patch_width_mm"] == 34.0
    cfg = load_config(parked["config"])
    assert cfg.markers.size_mm == 22.0 and cfg.tape.patch_width_mm == 34.0 and cfg.calibration.holds_mm is None


def test_unknown_schedule_is_refused(tmp_path):
    with pytest.raises(ValueError, match="schedule must be one of"):
        synth.write_session(str(tmp_path), schedule="sailing")
