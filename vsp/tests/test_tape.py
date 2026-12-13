import numpy as np
import pytest

from vsp import tape
from vsp.config import parse_config

try:
    import tomllib
except ModuleNotFoundError:          # Python 3.10
    import tomli as tomllib

TAPE = np.array([0.55, 0.12, 0.02])          # linear-light colours
GROUND = np.array([0.03, 0.03, 0.035])
ROPE = np.array([0.012, 0.012, 0.014])


def profile(edge, n=120, blur=1.5, tape_on_the_right=True):
    """Mean colour along a line that crosses one edge of a piece of tape, blurred as a lens blurs it."""
    x = np.arange(n, dtype=np.float64)
    cover = np.clip(x + 0.5 - edge, 0.0, 1.0)                 # share of each pixel that lies on the tape
    if not tape_on_the_right:
        cover = 1.0 - cover
    k = np.exp(-0.5 * (np.arange(-8, 9) / blur) ** 2)
    cover = np.convolve(np.pad(cover, 8, mode="edge"), k / k.sum(), mode="valid")
    return cover[:, None] * TAPE + (1.0 - cover[:, None]) * GROUND


def test_edge_linear_finds_a_blurred_edge_to_a_few_hundredths_of_a_pixel():
    for rough in (39.5, 40.3, 41.3):
        pos, sharp = tape.edge_linear(profile(40.3), rough, -1, gap=3, width=6, core=TAPE, reach=20)
        assert abs(pos - 40.3) < 0.03 and sharp > 0.1
    for rough in (79.7, 80.7, 81.6):
        pos, _ = tape.edge_linear(profile(80.7, tape_on_the_right=False), rough, 1, gap=3, width=6, core=TAPE, reach=20)
        assert abs(pos - 80.7) < 0.03


@pytest.mark.parametrize("rope", [(46, 53), (45, 50), (44, 52), (47, 58)])
def test_edge_linear_steps_past_something_lying_on_the_tape(rope):
    P = profile(40.3)
    P[rope[0]:rope[1]] = ROPE                                 # a dark rope across the tape, just inside its edge
    got = tape.edge_linear(P, 41.0, -1, gap=3, width=6, core=TAPE, reach=30)
    assert got is not None and abs(got[0] - 40.3) < 0.03


def test_edge_linear_gives_up_when_there_is_no_tape():
    flat = np.tile(GROUND, (120, 1))
    assert tape.edge_linear(flat, 40.0, -1, gap=3, width=6, core=TAPE, reach=20) is None
    P = profile(40.3)
    P[43:] = ROPE                                             # the tape is covered from just inside the edge onwards
    assert tape.edge_linear(P, 41.0, -1, gap=3, width=6, core=TAPE, reach=20) is None


def test_hue_helpers_cope_with_the_wrap_at_red():
    assert tape.hue_distance(np.array([350.0, 10.0, 180.0]), 0.0).tolist() == [10.0, 10.0, 180.0]
    med = tape.circular_median([358.0, 2.0, 0.0, 359.0, 1.0, 3.0, 357.0])
    assert tape.hue_distance(np.array([med]), 0.0)[0] < 1.0


@pytest.fixture(scope="module")
def setup(clean_frame):
    cfg = parse_config(tomllib.loads(clean_frame["config"])).tape
    return cfg, tape.make_setup(clean_frame["bgr"], cfg.stripe_box, cfg.patch_box, cfg.search)


def test_setup_measures_both_tapes_on_the_sample_frame(scene, clean_frame, setup):
    cfg, st = setup
    s, p = st.sample["stripe"], st.sample["patch"]
    # true sizes in the picture, from the scene geometry: the 87 mm stripe and the 34 mm patch
    so, po = scene.stripe_outline(), scene.patch_outline(clean_frame["meta"]["s"])
    stripe_px = 0.5 * (np.linalg.norm(so[1] - so[0]) + np.linalg.norm(so[2] - so[3]))
    patch_px = 0.5 * (np.linalg.norm(po[1] - po[0]) + np.linalg.norm(po[2] - po[3]))
    assert abs((s["R"] - s["L"]) - stripe_px) < 1.0
    assert abs((p["R"] - p["L"]) - patch_px) < 0.5
    # the rough, colour-based edges are what the measurement replaces: they make the patch look wider
    assert (p["Rc"] - p["Lc"]) - patch_px > 1.5
    assert abs(st.tilt_deg) < 10 and st.stripe.hue < 40 and 80 < st.patch.hue < 140


def off_line(point, a, b):
    """Distance from a point to the straight line through a and b."""
    d = (b - a) / np.linalg.norm(b - a)
    return float(abs((point - a)[0] * d[1] - (point - a)[1] * d[0]))


def test_measured_edges_lie_on_the_true_edges_of_the_tape(scene, clean_frame, setup):
    _, st = setup
    s = clean_frame["meta"]["s"]
    p, hx, hy = st.sample["patch"], 17.0, 10.5
    middle = (0.5 * (p["L"] + p["R"]), 0.5 * (p["T"] + p["B"]))
    edges = {"L": ((-hx, -hy), (-hx, hy)), "R": ((hx, -hy), (hx, hy)), "T": ((-hx, -hy), (hx, -hy)), "B": ((-hx, hy), (hx, hy))}
    for key, (a, b) in edges.items():
        point = st.to_frame([[p[key], middle[1]] if key in "LR" else [middle[0], p[key]]])[0]
        true_a = scene.project(scene.arm_local_to_world(a[0], a[1], s))
        true_b = scene.project(scene.arm_local_to_world(b[0], b[1], s))
        assert off_line(point, true_a, true_b) < 0.3, key


def test_tape_is_found_again_when_the_patch_has_moved(scene, clean_frame, setup):
    _, st = setup
    meta = dict(clean_frame["meta"], s=33.0, shake=(2.0, -1.5))
    bgr = np.ascontiguousarray(scene.render(1, meta)[..., ::-1])
    found = tape.find_tape(bgr, st)
    assert found["stripe"] is not None and found["patch"] is not None
    moved = found["patch"]["L"] - st.sample["patch"]["L"]
    a = scene.project(scene.arm_local_to_world(0, 0, 20.0))
    b = scene.project(scene.arm_local_to_world(0, 0, 33.0))
    assert abs(moved - np.linalg.norm(b - a)) < 3.0            # the patch followed the arm
    assert abs((found["stripe"]["L"] - st.sample["stripe"]["L"]) - 2.0) < 0.5    # and the stripe only the camera shake


def test_setup_says_what_is_wrong_with_a_box(clean_frame, setup):
    cfg, _ = setup
    deck = [20.0, 600.0, 120.0, 640.0]                         # a piece of bare deck
    with pytest.raises(tape.TapeError, match="patch box does not hold a strongly coloured area"):
        tape.make_setup(clean_frame["bgr"], cfg.stripe_box, deck, cfg.search)
    with pytest.raises(tape.TapeError, match="stripe box does not hold"):
        tape.make_setup(clean_frame["bgr"], deck, cfg.patch_box, cfg.search)
    with pytest.raises(tape.TapeError, match="search area is empty"):
        tape.make_setup(clean_frame["bgr"], cfg.stripe_box, cfg.patch_box, [5000.0, 5000.0, 6000.0, 6000.0])
