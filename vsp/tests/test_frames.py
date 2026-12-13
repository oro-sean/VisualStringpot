import datetime as dt

import cv2
import numpy as np
import pytest

from vsp import synth
from vsp.frames import FrameError, FrameSource, format_clock, parse_clock


def still(path, stamp=None, subsec=None):
    """A small picture; with a stamp it carries the EXIF time a camera would write."""
    img = np.full((48, 64, 3), 120, np.uint8)
    if stamp is None:
        cv2.imwrite(str(path), img)
    else:
        synth.save_frame(img, str(path), stamp, subsec)


def times(src):
    return [f.t for f in src.frames]


def test_frames_are_ordered_as_a_person_would_order_them(tmp_path):
    for name in ("img10.png", "img2.png", "IMG1.png"):
        still(tmp_path / name)
    src = FrameSource.from_stills(str(tmp_path))
    assert [f.name for f in src.frames] == ["IMG1.png", "img2.png", "img10.png"]
    assert times(src) == [0.0, 1.0, 2.0] and src.frames[0].clock is None
    assert "3 of 3 frames have no EXIF time, so frames are taken to be 1 s apart" in src.notes[0]


def test_times_come_from_the_cameras_timestamps(tmp_path):
    stamps = [("2022:04:06 16:19:31", None), ("2022:04:06 16:19:31", "500"), ("2022:04:06 16:19:32", None),
              ("2022:04:06 16:19:33", "250")]
    for i, (stamp, subsec) in enumerate(stamps):
        still(tmp_path / ("G%04d.JPG" % i), stamp, subsec)
    src = FrameSource.from_stills(str(tmp_path / "*.JPG"), clock_offset_s=3600.5)
    assert times(src) == [0.0, 0.5, 1.0, 2.25]
    assert src.frames[0].clock == dt.datetime(2022, 4, 6, 17, 19, 31, 500000)       # the offset moves the clock only
    assert src.notes == []


def test_frames_that_share_a_whole_second_are_spread_through_it(tmp_path):
    for i, sec in enumerate([31, 31, 32, 32, 33]):
        still(tmp_path / ("G%04d.JPG" % i), "2022:04:06 16:19:%02d" % sec)
    assert times(FrameSource.from_stills(str(tmp_path))) == [0.0, 0.5, 1.0, 1.5, 2.0]


def test_the_interval_setting_overrides_the_timestamps(tmp_path):
    for i in range(4):
        still(tmp_path / ("G%04d.JPG" % i), "2022:04:06 16:19:31")
    src = FrameSource.from_stills(str(tmp_path), interval_s=0.2)
    assert np.allclose(times(src), [0.0, 0.2, 0.4, 0.6])
    assert src.frames[3].clock == dt.datetime(2022, 4, 6, 16, 19, 31, 600000)
    assert "interval_s = 0.2" in src.notes[0]


def test_a_few_frames_without_a_timestamp_get_one_from_their_neighbours(tmp_path):
    for i in range(8):
        still(tmp_path / ("G%04d.JPG" % i), None if i in (0, 3, 7) else "2022:04:06 16:19:%02d" % (30 + 2 * i))
    src = FrameSource.from_stills(str(tmp_path))
    assert np.allclose(times(src), 2.0 * np.arange(8))
    assert src.frames[0].clock == dt.datetime(2022, 4, 6, 16, 19, 30) and src.frames[7].clock == dt.datetime(2022, 4, 6, 16, 19, 44)
    assert "3 of 8 frames have no EXIF time; times for them were filled in" in src.notes[0]


def test_every_s_keeps_one_frame_per_interval(tmp_path):
    for i in range(10):
        still(tmp_path / ("G%04d.JPG" % i), "2022:04:06 16:19:%02d" % (30 + i))
    src = FrameSource.from_stills(str(tmp_path), every_s=3)
    assert [f.name for f in src.frames] == ["G0000.JPG", "G0003.JPG", "G0006.JPG", "G0009.JPG"]
    assert [f.index for f in src.frames] == [0, 1, 2, 3] and times(src) == [0.0, 3.0, 6.0, 9.0]


def test_hidden_files_and_other_files_are_not_frames(tmp_path):
    still(tmp_path / "G0001.JPG")
    still(tmp_path / "G0002.JPG")
    (tmp_path / "._G0001.JPG").write_bytes(b"\x00\x05\x16\x07")          # what macOS leaves on a memory card
    (tmp_path / "notes.txt").write_text("not a frame")
    (tmp_path / "G0003.JPG").write_bytes(b"a damaged picture")
    src = FrameSource.from_stills(str(tmp_path))
    assert [f.name for f in src.frames] == ["G0001.JPG", "G0002.JPG", "G0003.JPG"]
    assert src.read(src.frames[0]).shape == (48, 64, 3)
    assert src.read(src.frames[2]) is None                               # reported later, not fatal


def test_no_frames_says_what_is_in_the_folder(tmp_path):
    (tmp_path / "clip.mp4").write_bytes(b"")
    with pytest.raises(FrameError, match=r"no frames match .*that folder holds clip\.mp4"):
        FrameSource.from_stills(str(tmp_path / "*.JPG"))
    with pytest.raises(FrameError, match="does not exist"):
        FrameSource.from_stills(str(tmp_path / "missing" / "*.JPG"))


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    """Thirty frames at 10 per second; frame i is a flat grey of level 20 + 7 i, so every frame can be told apart."""
    path = str(tmp_path_factory.mktemp("clip") / "clip.mp4")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    if not writer.isOpened():
        pytest.skip("this OpenCV build cannot write mp4 files")
    for i in range(30):
        writer.write(np.full((120, 160, 3), 20 + 7 * i, np.uint8))
    writer.release()
    return path


def test_video_frames_get_their_times_from_the_frame_rate(clip):
    src = FrameSource.from_video(clip, start_time="2026-06-01 10:00:00", clock_offset_s=-2)
    assert len(src) == 30 and src.fps == pytest.approx(10.0)
    assert src.frames[7].name == "f000007" and src.frames[7].t == pytest.approx(0.7)
    assert src.frames[10].clock == dt.datetime(2026, 6, 1, 9, 59, 59)
    assert FrameSource.from_video(clip).frames[0].clock is None


def test_video_frames_are_the_frames_asked_for(clip):
    src = FrameSource.from_video(clip, every_s=0.5)
    assert [f.video_index for f in src.frames] == [0, 5, 10, 15, 20, 25]
    for frame, img in src.images():                                      # walking through in order
        assert abs(float(img.mean()) - (20 + 7 * frame.video_index)) < 4
    assert abs(float(src.read(src.frames[4]).mean()) - (20 + 7 * 20)) < 4    # jumping straight to one frame


def test_a_bad_video_is_reported(tmp_path):
    with pytest.raises(FrameError, match="does not exist"):
        FrameSource.from_video(str(tmp_path / "none.mp4"))
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"this is not a video")
    with pytest.raises(FrameError, match="could not open|reports no frames"):
        FrameSource.from_video(str(bad))


def test_clock_text():
    assert parse_clock("2022-04-06T16:19:31.250") == dt.datetime(2022, 4, 6, 16, 19, 31, 250000)
    assert parse_clock("2022-04-06 16:19") == dt.datetime(2022, 4, 6, 16, 19)
    assert format_clock(dt.datetime(2022, 4, 6, 16, 19, 31, 250000)) == "2022-04-06T16:19:31.250"
    assert format_clock(None) == ""
    with pytest.raises(FrameError, match="write it like"):
        parse_clock("yesterday afternoon")
