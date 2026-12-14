from datetime import datetime, timedelta

import numpy as np
import pytest

from vsp_colour import config, series


def _cfg(**kw):
    d = {"input": {"frames": "x/*.JPG"}, "region": {"crop": [0, 0, 100, 100]},
         "stripe": {"box": [10, 10, 50, 20], "length_mm": 87}, "patch": {"box": [10, 40, 30, 60], "length_mm": 34}}
    for k, v in kw.items():
        d.setdefault(k, {}).update(v)
    return config.from_dict(d)


def test_px_to_mm_constant_and_changing_scale():
    assert series.px_to_mm(0, 100, [0.0, 200.0], 34.0) == pytest.approx(17.0)
    # length grows 10 px per 100 px: the integral, not the length at either end
    got = series.px_to_mm(0, 100, [0.1, 200.0], 34.0)
    assert got == pytest.approx(34.0 / 0.1 * np.log(210 / 200))
    assert 34 * 100 / 210 < got < 34 * 100 / 200


def test_despike_replaces_one_frame_and_keeps_steps():
    t = np.arange(12, dtype=float)
    v = np.array([0, 0, 0, 0, 9, 0, 0, 5, 5, 5, 5, 5], dtype=float)
    out, spike = series.despike(t, v, 5, 0.5)
    assert list(np.nonzero(spike)[0]) == [4]
    assert out[4] == 0
    assert list(out[7:]) == [5] * 5


def test_despike_leaves_ends_of_a_ramp_alone():
    t = np.arange(8, dtype=float)
    v = np.array([30, 30, 30, 30, 30, 20, 10, 0], dtype=float)
    _, spike = series.despike(t, v, 5, 0.5)
    assert not spike.any()


def test_fill_gaps_only_short_ones():
    t = np.array([0, 1, 2, 3, 4, 10, 11], dtype=float)
    v = np.array([0, np.nan, np.nan, 3, np.nan, np.nan, 11])
    out, filled = series.fill_gaps(t, v, 3.0)
    assert out[1] == pytest.approx(1) and out[2] == pytest.approx(2)
    assert np.isnan(out[4]) and np.isnan(out[5])
    assert list(np.nonzero(filled)[0]) == [1, 2]


def test_calibrate_offset_and_gain():
    t0 = datetime(2026, 6, 14, 10, 0, 0)
    times = [t0 + timedelta(seconds=i) for i in range(40)]
    clean = np.array([-50.0] * 20 + [-30.0] * 20)          # true 0 and 20.4 mm, read 2 % short
    cfg = _cfg(calibration={"known": [{"time": "2026-06-14 10:00:10", "mm": 0.0},
                                      {"time": "2026-06-14 10:00:30", "mm": 20.4}]})
    gain, off, cal = series.calibrate(cfg, times, clean)
    assert gain == 1.0 and off == pytest.approx(50.2)
    assert cal["fitted_gain"] == pytest.approx(1.02)
    cfg.fit_gain = True
    gain, off, cal = series.calibrate(cfg, times, clean)
    assert gain == pytest.approx(1.02) and all(abs(r["error"]) < 1e-9 for r in cal["rows"])


def test_parse_time_formats():
    assert series.parse_time("2026-06-14 10:00:10") == datetime(2026, 6, 14, 10, 0, 10)
    assert series.parse_time("2026:06:14 10:00:10") == datetime(2026, 6, 14, 10, 0, 10)
    with pytest.raises(ValueError):
        series.parse_time("10am")


def _rec(pL, pR, sL=100.0, sR=500.0, bgL=0.02, bgR=0.02):
    return dict(patch_L=pL, patch_R=pR, patch_found=True, patch_bgL=bgL, patch_bgR=bgR,
                stripe_L=sL, stripe_R=sR, stripe_found=True)


def test_build_hidden_end_uses_the_other_end():
    cfg = _cfg()
    t0 = datetime(2026, 6, 14)
    recs = [_rec(200.0 + i, 300.0 + i) for i in range(10)]
    recs.append(_rec(205.0, 290.0, bgR=0.005))     # right end hidden by something dark
    recs.append(_rec(215.0, 305.0, bgL=0.005))     # left end hidden
    recs.append(_rec(205.0, 290.0))                # length off, no way to tell
    s = series.build(cfg, [t0 + timedelta(seconds=i) for i in range(len(recs))], ["f"] * len(recs), recs)
    assert s.quality[:10] == ["ok"] * 10
    assert s.quality[10] == "one_end" and s.patch_c[10] == pytest.approx(255.0, abs=1e-6)
    assert s.quality[11] == "one_end" and s.patch_c[11] == pytest.approx(255.0, abs=1e-6)
    assert s.quality[12] == "length_off" and np.isnan(s.patch_c[12])
    # 100 px patch = 34 mm; patch centre 250 vs stripe centre 300
    assert s.raw_mm[0] == pytest.approx(-50 * 0.34)


def test_build_stripe_ruler():
    cfg = _cfg(measure={"ruler": "stripe"})
    t0 = datetime(2026, 6, 14)
    recs = [_rec(200.0, 300.0) for _ in range(6)]
    s = series.build(cfg, [t0 + timedelta(seconds=i) for i in range(6)], ["f"] * 6, recs)
    assert s.raw_mm[0] == pytest.approx(-50 * 87 / 400)


def test_build_missing_frames():
    cfg = _cfg()
    t0 = datetime(2026, 6, 14)
    recs = [_rec(200.0, 300.0) for _ in range(6)] + [None]
    s = series.build(cfg, [t0 + timedelta(seconds=i) for i in range(7)], ["f"] * 7, recs)
    assert s.quality[-1] == "missing" and np.isnan(s.raw_mm[-1])
