import numpy as np
import pytest

from vsp import series


def frames(n):
    return np.arange(n, dtype=float)


def test_despike_replaces_a_single_wild_reading():
    x = np.full(20, 5.0)
    x[7] = 7.0
    cleaned, replaced = series.despike(frames(20), x, spike_mm=0.3)
    assert replaced.nonzero()[0].tolist() == [7] and cleaned[7] == 5.0
    assert np.array_equal(np.delete(cleaned, 7), np.delete(x, 7))


def test_despike_replaces_a_spike_on_a_slow_move_by_the_line_through_its_neighbours():
    x = np.linspace(0.0, 1.9, 20)                         # 0.1 mm per frame
    x[9] += 1.5
    cleaned, replaced = series.despike(frames(20), x, spike_mm=0.3)
    assert replaced.nonzero()[0].tolist() == [9] and cleaned[9] == pytest.approx(0.9)


def test_despike_leaves_noise_and_small_real_movement_alone():
    rng = np.random.default_rng(1)
    x = 10.0 + rng.normal(0, 0.03, 2000)
    assert not series.despike(frames(2000), x, spike_mm=0.3)[1].any()


@pytest.mark.parametrize("x", [
    [29.0, 29.0, 29.0, 28.96, 27.2, 25.4, 23.6, 21.8, 20.0, 20.0, 20.0],          # a hold, then a quick move
    [np.nan, 29.0, 29.0, 28.96, 27.2, 25.4, 23.6, 21.8, 20.0, 20.0],              # the same after a missing frame
    [11.0, 11.0, 11.0, 12.77, np.nan, 16.4, np.nan, 20.0, 20.0, 20.0],            # a quick move with frames missing in it
    [5.0, 5.0, 5.0, 10.0, 9.5, 9.5, 9.5, 9.5],                                    # a sudden step that settles back a little
    [9.1, 9.4, 9.7, 10.0, 9.7, 9.4, 9.1],                                         # out and straight back
    [0.0, 5.0, 10.0, 5.0, 0.0, 0.0],                                              # the same, fast
    [5.0, 5.0, 7.0, 7.0, 5.0, 5.0],                                               # two readings in a row: not a spike
    [5.0, 7.0, 5.0],                                                              # too little either side to say
])
def test_despike_never_touches_real_movement(x):
    x = np.array(x)
    cleaned, replaced = series.despike(frames(len(x)), x, spike_mm=0.3)
    assert not replaced.any()
    assert np.array_equal(cleaned, x, equal_nan=True)


def test_despike_keeps_missing_readings_missing_and_looks_past_them():
    x = np.array([1.0, 1.0, np.nan, 9.0, 1.0, 1.0, 1.0, np.nan, np.nan, np.nan, np.nan, 4.0, 1.0, 1.0])
    cleaned, replaced = series.despike(frames(len(x)), x, spike_mm=0.3)
    assert np.isnan(cleaned[[2, 7, 8, 9, 10]]).all() and not replaced[[2, 7, 8, 9, 10]].any()
    assert replaced[3] and cleaned[3] == 1.0              # its neighbours are one and two frames away
    assert not replaced[11] and cleaned[11] == 4.0        # nothing close enough before it to compare with


def test_noise_sigma_ignores_a_move():
    rng = np.random.default_rng(0)
    x = np.r_[np.full(300, 2.0), np.linspace(2, 30, 60), np.full(300, 30.0)] + rng.normal(0, 0.05, 660)
    assert series.noise_sigma(x) == pytest.approx(0.05, rel=0.2)


def test_fill_gaps_only_fills_short_inside_gaps():
    t = np.arange(12.0)
    x = np.array([np.nan, 1, 2, np.nan, np.nan, 5, 6, np.nan, np.nan, np.nan, 10, np.nan])
    filled, was = series.fill_gaps(t, x, max_gap=2)
    assert filled[3] == 3 and filled[4] == 4 and was[3] and was[4]
    assert np.isnan(filled[7:10]).all()                 # a run of three is too long
    assert np.isnan(filled[0]) and np.isnan(filled[11])  # the ends are never invented
    assert not was[[0, 7, 8, 9, 11]].any()


def test_fill_gaps_uses_time_not_frame_count():
    t = np.array([0.0, 1.0, 5.0, 6.0])
    x = np.array([0.0, np.nan, np.nan, 6.0])
    filled, _ = series.fill_gaps(t, x, max_gap=5)
    assert np.allclose(filled, [0, 1, 5, 6])


def test_fill_gaps_does_not_guess_across_a_move():
    t = np.arange(8.0)
    x = np.array([10.0, 10.0, np.nan, 10.2, 10.2, np.nan, 12.0, 12.0])
    filled, was = series.fill_gaps(t, x, max_gap=5, max_step=0.5)
    assert filled[2] == pytest.approx(10.1) and was[2]
    assert np.isnan(filled[5]) and not was[5]           # 1.8 mm happened somewhere in that gap; nobody knows when


def staircase(levels, hold=12, move=4, noise=0.02, seed=0):
    rng = np.random.default_rng(seed)
    x = []
    for j, lv in enumerate(levels):
        x += [lv] * hold
        if j + 1 < len(levels):
            x += list(np.linspace(lv, levels[j + 1], move + 2)[1:-1])
    x = np.array(x) + rng.normal(0, noise, len(x))
    return np.arange(len(x), dtype=float), x


def test_find_holds_on_a_staircase():
    levels = [2, 11, 20, 29, 38, 29, 20, 11, 2]
    t, x = staircase(levels)
    holds = series.find_holds(t, x, min_hold_s=5, band=0.3)
    assert len(holds) == len(levels)
    for h, lv in zip(holds, levels):
        assert abs(h.value - lv) < 0.05
        assert h.n >= 10


def test_a_slow_steady_move_is_not_a_row_of_holds():
    rng = np.random.default_rng(3)
    t = np.arange(900.0)
    x = np.r_[np.full(100, 2.0), np.linspace(2, 30, 700), np.full(100, 30.0)] + rng.normal(0, 0.03, 900)
    holds = series.find_holds(t, x, min_hold_s=5, band=0.3)
    assert len(holds) == 2
    assert abs(holds[0].value - 2) < 0.05 and abs(holds[1].value - 30) < 0.05


def test_a_small_step_splits_a_hold_in_two():
    rng = np.random.default_rng(4)
    t = np.arange(400.0)
    x = np.r_[np.full(200, 12.0), np.full(200, 12.3)] + rng.normal(0, 0.03, 400)
    holds = series.find_holds(t, x, min_hold_s=5, band=0.3)
    assert len(holds) == 2
    assert abs(holds[0].value - 12.0) < 0.03 and abs(holds[1].value - 12.3) < 0.03


def test_a_long_gap_ends_a_hold():
    t = np.arange(60.0)
    x = np.full(60, 5.0)
    x[20:40] = np.nan
    holds = series.find_holds(t, x, min_hold_s=5, band=0.3)
    assert [(h.first, h.last) for h in holds] == [(0, 19), (40, 59)]


def test_too_short_a_stop_is_not_a_hold():
    t = np.arange(40.0)
    x = np.r_[np.linspace(0, 9.5, 18), np.full(3, 10.0), np.linspace(10.5, 20, 19)]
    assert series.find_holds(t, x, min_hold_s=5, band=0.3) == []
