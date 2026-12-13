"""Whole sessions, from frames on disk to calibrated positions, compared with the truth they were drawn from."""
import json
import os
import shutil

import cv2
import numpy as np
import pandas as pd
import pytest

from conftest import drop_table, set_key, variant
from vsp import pipeline, report, score
from vsp.config import load_config
from vsp.pipeline import SessionError


def errors(res, truth):
    e = res.position - truth
    return e[np.isfinite(e)]


def rms(e):
    return float(np.sqrt(np.mean(np.square(e))))


def calibration(**keys):
    def edit(text):
        for key, value in keys.items():
            text = set_key(text, "calibration", key, value)
        return text
    return edit


# ---------------------------------------------------------------------------- the dock test
def test_the_dock_test_passes_with_every_frame_close_to_the_truth(dock_result, dock_truth):
    res, cal = dock_result, dock_result.calibration
    assert len(res.holds) == 9 and len(cal.points) == 9
    assert cal.applied and cal.passed is True and cal.worst_error < 0.1
    assert cal.gain == 1.0 and not cal.used_fitted_scale
    assert abs(cal.fitted_gain - 1.0) < 0.003                 # the tool's own scale is right without help
    e = errors(res, dock_truth)
    assert e.size == 140                                      # every frame has a reading
    assert rms(e) < 0.03 and np.abs(e).max() < 0.15
    assert not res.spikes.any()                               # quick moves between holds are not mistaken for spikes


def test_both_methods_are_used_and_agree(dock_result):
    res = dock_result
    counts = {m: int(np.sum(res.method == m)) for m in ("markers", "tape", "filled", "none")}
    assert counts["markers"] >= 130 and counts["tape"] >= 1 and counts["none"] == 0
    assert res.fuse_info["matched"] and res.fuse_info["agreement_sigma_mm"] < 0.05
    assert abs(res.fuse_info["scale_ratio"] - 1.0) < 0.006
    first_tape = int(np.nonzero(res.method == "tape")[0][0])
    assert "marker" in res.quality[first_tape]                # a frame read from the tape says why the markers were not used
    # a frame read by the leading method is not marked down for what the other method made of it
    led = [q for q, m in zip(res.quality, res.method) if m == "markers"]
    assert not any(word in q for q in led for word in ("tape", "stripe", "patch"))
    assert res.series["tape"].flags["tape_no_reading"][res.method == "markers"].any()
    assert res.quality.count("ok") >= 130
    info = res.series["markers"].info
    assert info["scale_model"] == "linear" and info["axis_source"] == "session"
    # the moving parts are further from the camera than the deck: one scale for the picture would be badly out
    assert info["fixed_marker_px_per_mm"] / info["scale_px_per_mm"] > 1.15


def test_markers_alone(dock, dock_truth):
    res = pipeline.run_session(variant(dock, "markers", lambda t: drop_table(t, "tape")))
    assert set(res.series) == {"markers"} and res.fuse_info is None and res.tape_setup is None
    assert res.calibration.passed and len(res.holds) == 9
    e = errors(res, dock_truth)
    assert e.size >= 134 and rms(e) < 0.02 and np.abs(e).max() < 0.08


def test_tape_alone(dock, dock_truth):
    res = pipeline.run_session(variant(dock, "tape", lambda t: drop_table(t, "markers")))
    assert set(res.series) == {"tape"} and res.detections.fixed is None
    assert res.calibration.passed and len(res.holds) == 9 and abs(res.calibration.fitted_gain - 1.0) < 0.006
    e = errors(res, dock_truth)
    assert e.size >= 128 and rms(e) < 0.06 and np.abs(e).max() < 0.25


def test_tape_can_lead_with_the_markers_filling_in(dock, dock_result, dock_truth):
    res = pipeline.run_session(variant(dock, "prefer_tape", lambda t: set_key(t, "measure", "prefer", '"tape"')))
    assert res.cache_used and res.fuse_info["primary"] == "tape"
    assert (res.method == "tape").sum() > 120 and (res.method == "markers").sum() >= 1
    assert res.calibration.passed and np.abs(errors(res, dock_truth)).max() < 0.25


def test_every_other_frame(dock, dock_truth):
    res = pipeline.run_session(variant(dock, "thin", lambda t: set_key(t, "input", "every_s", "2.0"), reuse_detections=False))
    assert len(res.source) == 70 and res.source.frames[1].name == "G0010003.JPG"
    assert res.calibration.passed and len(res.holds) == 9
    assert np.abs(errors(res, dock_truth[::2])).max() < 0.15


# ---------------------------------------------------------------------------- saved detections
def test_detections_are_reused_until_something_that_matters_changes(dock, dock_result):
    again = pipeline.run_session(variant(dock, "again"))
    assert again.cache_used and np.array_equal(again.position, dock_result.position, equal_nan=True)
    # the tone curve changes what is measured in every frame, so saved detections no longer apply
    other = pipeline.run_session(variant(dock, "gamma", lambda t: set_key(t, "measure", "gamma", "2.0")))
    assert not other.cache_used
    assert pipeline.run_session(load_config(os.path.join(dock["dir"], "config_gamma.toml"))).cache_used


# ---------------------------------------------------------------------------- known positions
def test_a_wrong_number_of_known_positions_is_reported_and_not_applied(dock, dock_result):
    res = pipeline.run_session(variant(dock, "three", calibration(holds_mm="[2.0, 11.0, 20.0]")))
    cal = res.calibration
    assert not cal.applied and cal.passed is None and not cal.points
    assert "holds_mm lists 3 positions but 9 holds were found" in cal.notes[0]
    assert abs(np.nanmedian(res.position[:10])) < 0.05        # positions fall back to zero at the start


def test_one_known_position_sets_the_zero_and_nothing_else(dock, dock_result, dock_truth):
    res = pipeline.run_session(variant(dock, "one", calibration(holds_mm="[2.0, nan, nan, nan, nan, nan, nan, nan, nan]")))
    cal = res.calibration
    assert cal.applied and cal.passed is None and cal.source == "one known position" and cal.gain == 1.0
    assert np.abs(errors(res, dock_truth)).max() < 0.15


def test_known_positions_that_disagree_with_the_scale(dock, dock_result):
    stretched = "[%s]" % ", ".join("%.2f" % (1.1 * h) for h in dock["holds_mm"])
    cal = pipeline.run_session(variant(dock, "stretch", calibration(holds_mm=stretched))).calibration
    assert cal.applied and cal.passed is False and cal.worst_error > 1.0      # the dock test fails and says so
    assert cal.gain == 1.0 and cal.fitted_gain == pytest.approx(1.1, abs=0.004)
    fitted = pipeline.run_session(variant(dock, "stretch_fit", calibration(holds_mm=stretched, fit_gain="true"))).calibration
    assert fitted.used_fitted_scale and fitted.passed is True and fitted.gain == pytest.approx(1.1, abs=0.004)
    carried = pipeline.run_session(variant(dock, "stretch_gain", calibration(holds_mm=stretched, gain="1.1"))).calibration
    assert carried.gain == 1.1 and carried.passed is True and carried.fitted_gain == pytest.approx(1.0, abs=0.004)


def test_known_positions_named_by_clock_time_file_name_and_seconds(dock, dock_result, dock_truth):
    def edit(text):
        return drop_table(text, "calibration") + (
            '[[calibration.point]]\nmm = 2.0\nstart = "16:19:32"\nend = "16:19:41"\n'
            '[[calibration.point]]\nmm = 38.0\nstart = "G0010066.JPG"\nend = "G0010075"\n'
            '[[calibration.point]]\nmm = 20.0\nstart = 97.0\nend = 106.5\n')
    res = pipeline.run_session(variant(dock, "points", edit))
    cal = res.calibration
    assert [(p.first, p.last) for p in cal.points] == [(1, 10), (65, 74), (97, 106)]
    assert cal.applied and cal.passed is True and cal.worst_error < 0.1
    assert np.abs(errors(res, dock_truth)).max() < 0.15


def test_a_known_position_outside_the_session_is_reported(dock, dock_result):
    def edit(text):
        return drop_table(text, "calibration") + '[[calibration.point]]\nmm = 2.0\nstart = "18:00:00"\nend = "18:00:10"\n'
    cal = pipeline.run_session(variant(dock, "late", edit)).calibration
    assert not cal.applied and "starts after the last frame" in cal.notes[0]


def test_direction_can_be_flipped_and_known_positions_set_it_anyway(dock, dock_result, dock_truth):
    flipped = pipeline.run_session(variant(dock, "invert",
                                           lambda t: set_key(drop_table(t, "calibration"), "measure", "invert", "true")))
    k = np.isfinite(flipped.position)
    assert np.polyfit(dock_truth[k], flipped.position[k], 1)[0] == pytest.approx(-1.0, abs=0.005)
    # with known positions the direction follows them, whichever way the picture runs
    res = pipeline.run_session(variant(dock, "invert_known", lambda t: set_key(t, "measure", "invert", "true")))
    assert res.calibration.reversed and res.calibration.passed and np.abs(errors(res, dock_truth)).max() < 0.15


def test_cleaning_can_be_switched_off(dock, dock_result):
    res = pipeline.run_session(variant(dock, "raw", lambda t: set_key(t, "clean", "enabled", "false")))
    assert not res.filled.any() and not res.spikes.any()
    assert np.array_equal(res.position, res.raw, equal_nan=True)
    # the frames left without a reading are the ones the clean-up fills or gives up on
    missing = np.isnan(res.position)
    assert np.array_equal(res.method == "none", missing)
    assert np.array_equal(missing, dock_result.filled | np.isnan(dock_result.position))


# ---------------------------------------------------------------------------- sessions that cannot be measured
def test_a_missing_marker_is_reported_with_the_ids_that_were_seen(dock):
    cfg = variant(dock, "id7", lambda t: set_key(t, "markers", "moving_id", "7"), reuse_detections=False)
    with pytest.raises(SessionError, match=r"Marker moving_id = 7 was not found in any of the 7 frames checked\. "
                                           r"Markers with these IDs were seen instead: 1\."):
        pipeline.run_session(cfg)


def test_the_wrong_dictionary_is_reported(dock):
    cfg = variant(dock, "dict", lambda t: set_key(t, "markers", "dictionary", '"5x5_50"'), reuse_detections=False)
    with pytest.raises(SessionError, match=r"Markers fixed_id = 0 and moving_id = 1 were not found .* No marker of "
                                           r"dictionary 5x5_50 was seen at all"):
        pipeline.run_session(cfg)


def test_a_tape_box_in_the_wrong_place_is_reported(dock):
    cfg = variant(dock, "box", lambda t: set_key(t, "tape", "patch_box", "[20, 600, 120, 640]"), reuse_detections=False)
    with pytest.raises(SessionError, match=r"Tape setup on frame G0010001\.JPG failed: the patch box does not hold a "
                                           r"strongly coloured area"):
        pipeline.run_session(cfg)


def test_the_sample_frame_must_be_one_of_the_frames(dock):
    cfg = variant(dock, "sample", lambda t: set_key(t, "tape", "sample_frame", '"G0019999.JPG"'), reuse_detections=False)
    with pytest.raises(SessionError, match=r"sample_frame 'G0019999\.JPG' in \[tape\] is not one of the frames"):
        pipeline.run_session(cfg)
    cfg = variant(dock, "sample", lambda t: set_key(t, "tape", "sample_frame", "500"), reuse_detections=False)
    with pytest.raises(SessionError, match=r"sample_frame 500 in \[tape\] is beyond the last frame \(140\)"):
        pipeline.run_session(cfg)


def test_a_session_needs_at_least_three_frames(dock):
    cfg = variant(dock, "two", lambda t: set_key(t, "input", "frames", '"frames/G001000[12].JPG"'), reuse_detections=False)
    with pytest.raises(SessionError, match="only 2 frames"):
        pipeline.run_session(cfg)


# ---------------------------------------------------------------------------- other kinds of session
def parked_truth(parked):
    with open(parked["truth"]) as fh:
        return np.array([f["s"] for f in json.load(fh)["frames"]])


def test_a_mast_that_hardly_moves(parked):
    res = pipeline.run_session(load_config(parked["config"]))
    info = res.series["markers"].info
    assert info["axis_source"] == "marker" and info["scale_model"] == "constant"
    assert any("too little to find the direction of travel" in note for note in res.notes)
    assert res.series["tape"].info["scale_model"] == "polynomial of degree 1"
    assert np.ptp(res.position - parked_truth(parked)) < 0.05          # the 0.4 mm step half way is followed
    assert [(h.first, h.last) for h in res.holds] == [(0, 19), (20, 39)]
    assert res.holds[1].value - res.holds[0].value == pytest.approx(0.4, abs=0.03)
    assert res.calibration.source == "none" and abs(np.median(res.position[:10])) < 1e-9


def test_a_damaged_frame_is_noted_and_skipped(parked, tmp_path):
    shutil.copytree(parked["frames_dir"], str(tmp_path / "frames"))
    shutil.copy(parked["config"], str(tmp_path / "config.toml"))
    names = sorted(os.listdir(str(tmp_path / "frames")))
    (tmp_path / "frames" / names[7]).write_bytes(b"a damaged picture")
    res = pipeline.run_session(load_config(str(tmp_path / "config.toml")))
    assert not res.detections.read_ok[7] and res.detections.read_ok.sum() == 39
    assert "1 frame could not be read and has no reading." in res.notes
    assert any("1 of 40 frames have no EXIF time" in note for note in res.notes)
    assert res.source.frames[7].t == pytest.approx(7.0)               # its time comes from its neighbours
    assert res.method[7] == "filled" and "filled" in res.quality[7]
    assert np.ptp(res.position - parked_truth(parked)) < 0.05


def test_a_video_is_measured_like_stills(parked, tmp_path):
    names = sorted(os.listdir(parked["frames_dir"]))
    first = cv2.imread(os.path.join(parked["frames_dir"], names[0]))
    writer = cv2.VideoWriter(str(tmp_path / "clip.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 2.0, (first.shape[1], first.shape[0]))
    if not writer.isOpened():
        pytest.skip("this OpenCV build cannot write mp4 files")
    for name in names:
        writer.write(cv2.imread(os.path.join(parked["frames_dir"], name)))
    writer.release()
    with open(parked["config"]) as fh:
        text = fh.read().replace('frames = "frames/*.JPG"', 'video = "clip.mp4"\nstart_time = "2026-06-01 10:00:00"')
    (tmp_path / "config.toml").write_text(text)
    res = pipeline.run_session(load_config(str(tmp_path / "config.toml")))
    assert res.source.kind == "video" and len(res.source) == 40
    assert res.source.frames[2].t == pytest.approx(1.0) and res.source.frames[2].clock.second == 1
    assert np.isfinite(res.position).sum() >= 38
    assert np.nanmedian(res.position[20:]) - np.nanmedian(res.position[:20]) == pytest.approx(0.4, abs=0.08)


# ---------------------------------------------------------------------------- what is written
def test_the_output_files(dock, dock_result):
    out = report.write_outputs(dock_result)
    folder = out["dir"]
    pos = pd.read_csv(os.path.join(folder, "positions.csv"))
    assert list(pos.columns) == ["frame", "time", "t_s", "position_mm", "raw_mm", "method", "quality"]
    assert len(pos) == 140 and pos["frame"][0] == "G0010001.JPG" and pos["time"][0] == "2022-04-06T16:19:31.000"
    assert pos["t_s"][2] == 2.0 and set(pos["method"]) <= {"markers", "tape", "filled", "none"}
    holds = pd.read_csv(os.path.join(folder, "holds.csv"))
    assert holds["known_mm"].tolist() == dock["holds_mm"] and holds["error_mm"].abs().max() < 0.1
    diag = pd.read_csv(os.path.join(folder, "diagnostics.csv"))
    assert len(diag) == 140
    assert {"native_mm", "marker_scale_px_per_mm", "patch_width_px", "flag_no_moving_marker", "flag_patch_edge_hidden"} <= set(diag.columns)
    with open(os.path.join(folder, "report.txt")) as fh:
        text = fh.read()
    assert text == out["text"] and "PASS" in text and "MARKERS AGAINST TAPE" in text and "9 used." in text

    def refuse(constant):
        raise AssertionError("report.json holds %s, which is not JSON" % constant)
    with open(os.path.join(folder, "report.json")) as fh:
        data = json.loads(fh.read(), parse_constant=refuse)
    assert data["calibration"]["passed"] is True and data["session"]["frames"] == 140 and len(data["holds"]) == 9
    assert data["readings"]["by_method"]["markers"] >= 130
    pictures = sorted(os.listdir(os.path.join(folder, "overlays")))
    assert len(pictures) >= 6 and all(p.endswith(".jpg") for p in pictures)
    assert any(p.endswith("_check.jpg") for p in pictures)             # frames not read plainly are always shown
    assert cv2.imread(os.path.join(folder, "overlays", pictures[0])).shape[1] == 1200
    if "series.png" in out["files"]:
        assert os.path.getsize(os.path.join(folder, "series.png")) > 10000
    else:
        assert any("matplotlib is not installed" in note for note in dock_result.notes)


def test_pictures_can_be_left_out(dock, dock_result):
    res = pipeline.run_session(variant(dock, "plain"))
    out = report.write_outputs(res, overlays=False, plot=False)
    assert sorted(os.listdir(out["dir"])) == ["detections.npz", "diagnostics.csv", "holds.csv", "positions.csv",
                                              "report.json", "report.txt"]
    assert "detections reused from the last run" in out["text"]


def test_scoring_against_the_truth(dock, dock_result, tmp_path):
    res = pipeline.run_session(variant(dock, "scored"))
    out = report.write_outputs(res, overlays=False, plot=False)
    sc = score.score_run(score.find_positions(out["dir"]), dock["truth"])
    assert sc["frames"] == 140 and sc["coverage_pct"] == 100.0 and abs(sc["scale_error_pct"]) < 0.3
    assert sc["as_written"]["max_mm"] < 0.15 and sc["by_condition"]["clean"]["frames"] > 50
    assert sc["true_holds_mm"] == dock["holds_mm"]
    assert "Scale error" in score.score_text(sc)
    with pytest.raises(ValueError, match="no positions.csv"):
        score.find_positions(str(tmp_path))
