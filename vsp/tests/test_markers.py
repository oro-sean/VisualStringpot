import cv2
import numpy as np
import pytest

from conftest import side_of
from vsp import markers


def drawn_square(side=60.4, angle_deg=7.0, centre=(100.3, 99.6), size=200, blur=1.1, dark=0.012, paper=0.82, gamma=2.2):
    """A dark square on light paper, blurred in linear light and then gamma-encoded as a camera does."""
    a = np.radians(angle_deg)
    ex, ey = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    c, h = np.array(centre), side / 2.0
    corners = np.array([c - h * ex - h * ey, c + h * ex - h * ey, c + h * ex + h * ey, c - h * ex + h * ey])
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    u = (xx - c[0]) * ex[0] + (yy - c[1]) * ex[1]
    v = (xx - c[0]) * ey[0] + (yy - c[1]) * ey[1]
    cover = np.clip(0.5 - (np.maximum(np.abs(u), np.abs(v)) - h), 0.0, 1.0)
    light = cv2.GaussianBlur(paper + (dark - paper) * cover, (0, 0), blur)
    return np.clip(255.0 * light ** (1.0 / gamma) + 0.5, 0, 255).astype(np.uint8), corners


def test_refine_quad_finds_the_true_corners():
    gray, truth = drawn_square()
    rough = truth + np.array([[1.2, -0.8], [-0.9, 1.1], [0.7, 0.9], [-1.0, -0.6]])
    corners, scatter, white = markers.refine_quad(gray, rough, markers.linear_lut(2.2))
    assert np.abs(corners - truth).max() < 0.1
    assert scatter < 0.1
    assert abs(white - 255.0 * 0.82 ** (1 / 2.2)) < 3.0


def test_reading_the_picture_as_if_it_were_linear_shrinks_the_square():
    # the reason the corners are measured in linear light: without it every edge sits about
    # half a pixel inside the true one, and the marker looks smaller than it is
    gray, truth = drawn_square()
    naive = markers.refine_quad(gray, truth, markers.linear_lut(1.0))[0]
    good = markers.refine_quad(gray, truth, markers.linear_lut(2.2))[0]
    assert side_of(truth) - side_of(naive) > 0.8
    assert abs(side_of(good) - side_of(truth)) < 0.05


def test_refine_quad_gives_up_instead_of_guessing():
    lut = markers.linear_lut(2.2)
    flat = np.full((120, 120), 128, np.uint8)
    quad = np.array([[30, 30], [90, 30], [90, 90], [30, 90]], dtype=np.float64)
    assert markers.refine_quad(flat, quad, lut) is None                 # nothing there
    assert markers.refine_quad(flat, quad * 0.1, lut) is None           # too small to measure
    gray, truth = drawn_square()
    gray[:, 125:] = 140                                                 # something lies over the right-hand side
    assert markers.refine_quad(gray, truth, lut) is None


def test_finder_reads_both_markers_on_a_clean_frame(scene, clean_frame):
    found = markers.MarkerFinder("4x4_50", (0, 1)).find(clean_frame["gray"])
    assert sorted(found) == [0, 1]
    fixed, moving = scene.tag_corners(clean_frame["meta"]["s"])
    for mid, truth in ((0, fixed), (1, moving)):
        ob = found[mid]
        assert ob.refined
        # same corner order, top-left first; the lens bows the sides, which costs a few tenths of a pixel
        assert np.abs(ob.corners - truth).max() < 0.8
        assert np.linalg.norm(ob.corners.mean(0) - truth.mean(0)) < 0.6
        assert abs(side_of(ob.corners) / side_of(truth) - 1.0) < 0.004
        # OpenCV's own corners make the marker look more than one percent too small at this size
        assert side_of(ob.raw) / side_of(truth) < 0.99


def test_shrinking_the_search_or_boxing_it_does_not_change_the_answer(clean_frame):
    gray = clean_frame["gray"]
    base = markers.MarkerFinder("4x4_50", (0, 1)).find(gray)
    small = markers.MarkerFinder("4x4_50", (0, 1), shrink=2).find(gray)
    for mid in (0, 1):
        assert np.abs(small[mid].corners - base[mid].corners).max() < 0.1
    x0, y0 = base[0].corners.min(0) - 40
    x1, y1 = base[0].corners.max(0) + 40
    boxed = markers.MarkerFinder("4x4_50", (0, 1), search=[x0, y0, x1, y1]).find(gray)
    assert list(boxed) == [0]
    assert np.abs(boxed[0].corners - base[0].corners).max() < 0.05


def test_other_ids_are_ignored_but_can_be_listed(clean_frame):
    finder = markers.MarkerFinder("4x4_50", (5, 6))
    assert finder.find(clean_frame["gray"]) == {}
    assert finder.all_ids(clean_frame["gray"]) == [0, 1]


def test_dictionary_names():
    assert markers.cells_across("4X4_50") == 6 and markers.cells_across("5x5_100") == 7
    assert markers.cells_across("apriltag_36h11") == 8
    assert markers.get_dictionary("6x6_250") is not None
    with pytest.raises(ValueError, match="unknown marker dictionary"):
        markers.get_dictionary("7x7_1000")
