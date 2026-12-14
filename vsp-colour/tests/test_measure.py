import json

import numpy as np
import pytest

from vsp_colour import colours, config, frames, measure


@pytest.fixture(scope="module")
def learned(tmp_path_factory):
    import conftest as sc
    folder = tmp_path_factory.mktemp("learn")
    cfg = config.load(sc.write_session(folder, [0, 10, 20, 30, 15, 5]))
    fr = frames.list_frames(cfg.frames_glob())
    model, pics = colours.learn(cfg, fr, log=lambda *a: None)
    return cfg, model, pics


def test_shade_moves_a_colour_less_than_a_change_of_colour():
    orange = np.array([[[30, 95, 240]]], np.uint8)
    shaded = np.array([[[18, 57, 150]]], np.uint8)
    green = np.array([[[70, 225, 120]]], np.uint8)
    f = lambda c: colours.features(c, 0.35)[0, 0]
    assert np.linalg.norm(f(orange) - f(shaded)) < 0.25 * np.linalg.norm(f(orange) - f(green))


def test_learn_picks_the_tapes_and_the_tilt(learned, scene):
    cfg, model, pics = learned
    assert not set(model.stripe.clusters) & set(model.patch.clusters)
    assert abs(model.angle_deg - scene.TILT_DEG) < 0.1
    bgr = np.asarray(model.centre_bgr)
    stripe = bgr[model.stripe.clusters[0]]
    patch = bgr[model.patch.clusters[0]]
    assert stripe[2] > 180 and stripe[0] < 90          # orange: lots of red, little blue
    assert patch[1] > 180 and patch[2] < 150           # green


def test_model_round_trips_through_json(learned):
    _, model, _ = learned
    again = colours.Model.from_dict(json.loads(json.dumps(model.to_dict())))
    assert again == model


@pytest.mark.parametrize("travel", [0.0, 7.3, 18.0, 30.0])
def test_ends_to_a_fraction_of_a_pixel(learned, scene, travel):
    cfg, model, _ = learned
    x0, y0, x1, y1 = cfg.region
    r = measure.measure_frame(scene.render(travel)[y0:y1, x0:x1], model, measure.linear_lut(2.2))
    assert r["patch_found"] and r["stripe_found"]
    assert abs((r["patch_R"] - r["patch_L"]) - scene.PATCH_MM * scene.PX_PER_MM) < 0.5
    assert abs((r["stripe_R"] - r["stripe_L"]) - scene.STRIPE_LEN) < 0.5
    offset = 0.5 * (r["patch_L"] + r["patch_R"]) - 0.5 * (r["stripe_L"] + r["stripe_R"])
    assert abs(offset - scene.truth_mm(travel) * scene.PX_PER_MM) < 0.15


def test_ends_do_not_move_with_shade(learned, scene):
    cfg, model, _ = learned
    x0, y0, x1, y1 = cfg.region
    lut = measure.linear_lut(2.2)
    a = measure.measure_frame(scene.render(12.0, shade=1.0)[y0:y1, x0:x1], model, lut)
    b = measure.measure_frame(scene.render(12.0, shade=0.45)[y0:y1, x0:x1], model, lut)
    for k in ("patch_L", "patch_R", "stripe_L", "stripe_R"):
        assert abs(a[k] - b[k]) < 0.15, k


def test_a_rope_across_an_end_hides_that_end(learned, scene):
    cfg, model, _ = learned
    x0, y0, x1, y1 = cfg.region
    right_end = scene.PATCH_X0 + 10 * scene.PX_PER_MM + 75
    r = measure.measure_frame(scene.render(10.0, rope_x=right_end)[y0:y1, x0:x1], model, measure.linear_lut(2.2))
    clean = measure.measure_frame(scene.render(10.0)[y0:y1, x0:x1], model, measure.linear_lut(2.2))
    assert abs(r["patch_L"] - clean["patch_L"]) < 0.15
    # the right end is either not placed, or placed short with a darker background than the left's
    if np.isfinite(r["patch_R"]):
        assert r["patch_R"] < clean["patch_R"] - 2
        assert r["patch_bgR"] < r["patch_bgL"] / 1.6


def test_a_rope_across_the_middle_does_not_move_the_ends(learned, scene):
    cfg, model, _ = learned
    x0, y0, x1, y1 = cfg.region
    lut = measure.linear_lut(2.2)
    mid = scene.PATCH_X0 + 10 * scene.PX_PER_MM + 20
    a = measure.measure_frame(scene.render(10.0)[y0:y1, x0:x1], model, lut)
    b = measure.measure_frame(scene.render(10.0, rope_x=mid)[y0:y1, x0:x1], model, lut)
    assert abs(a["patch_L"] - b["patch_L"]) < 0.15
    assert abs(a["patch_R"] - b["patch_R"]) < 0.15


def test_no_patch_in_the_picture_is_not_found(learned, scene):
    cfg, model, _ = learned
    x0, y0, x1, y1 = cfg.region
    img = scene.render(10.0)
    img[150:380, :] = scene.DARK
    r = measure.measure_frame(img[y0:y1, x0:x1], model, measure.linear_lut(2.2))
    assert not r["patch_found"] and np.isnan(r["patch_L"])
    assert r["stripe_found"]


def test_boxes_on_nothing_coloured_are_refused(scene, tmp_path):
    p = scene.write_session(tmp_path, [0, 10])
    cfg = config.load(p)
    cfg.patch.box = (40, 600, 200, 670)          # plain deck
    with pytest.raises(config.ConfigError, match="patch box"):
        colours.learn(cfg, frames.list_frames(cfg.frames_glob()), log=lambda *a: None)
