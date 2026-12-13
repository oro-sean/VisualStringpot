# vsp: mast gate position from a deck camera

`vsp` reads the fore-and-aft position of the mast at the deck (the mast gate) from a camera fixed to the deck.
Every frame is measured on its own from two targets, one fixed to the deck and one on the part that moves with
the mast. The targets can be printed square markers, coloured tape, or both. The result is a table with the
time, the position in millimetres and a quality word for every frame, ready to put beside a load-cell log.

It replaces the notebooks in the folder above, which are kept as they were.

![A frame with the detections drawn on](docs/check_frame.jpg)

*A check picture written by the tool, here on a synthetic frame: the two markers, the edges of the tape, and the
reading for the frame along the top.*

## What it does

1. Reads a folder of stills or a video, one frame at a time, with times from the camera clock.
2. Finds the targets: markers by their ID, tape by colours learned once from a sample frame.
3. Measures them to a fraction of a pixel and turns pixels into millimetres with the moving target's own size as
   the ruler, so the ruler is always at the same distance from the camera as the thing being measured.
4. Drops frames that fail a size or position check instead of reporting them.
5. Replaces single-frame spikes and fills short gaps, and keeps the untouched values beside the cleaned ones.
6. Checks itself against positions set by hand (the dock test), then writes CSV files, a report and check pictures.

Everything about a session is in one config file.

## Install

Python 3.10 or newer is needed. From the top folder of this repository:

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install "./vsp[plot]"
```

This installs NumPy, OpenCV, pandas and Pillow, and matplotlib for the plot of the session. A fresh environment
is the safe choice: the tool asks for `opencv-python-headless`, which does not sit well beside another OpenCV
package in the same environment.

## Check that it works

```
vsp selftest
```

draws a short synthetic dock test (140 frames with a known answer), measures it and compares. It takes about
fifteen seconds and should end like this (the last digits can differ a little from one machine to another):

```
  ok   every hold found                       9 of 9
  ok   every known position within 0.3 mm     worst 0.020 mm
  ok   scale within 0.5 %                     +0.032 %
  ok   frames read                            100.0 %
  ok   error against the true travel          rms 0.007 mm, worst 0.027 mm
Self-test passed (140 synthetic frames, vsp 0.1.0).
```

`vsp selftest --keep some_folder` keeps the frames, the config and all the outputs, which is a quick way to see
what a finished session looks like.

## Quick start

```
vsp markers -o markers.pdf     # a sheet to print: ID 0 goes on the deck, ID 1 on the part that moves
vsp init session.toml          # a starter config with every setting explained
vsp preview session.toml       # one frame with a pixel grid and what was found on it
vsp run session.toml           # measure the session
```

In `session.toml`, point `frames` at the pictures and set `size_mm` to the side of the printed black square.
`vsp preview` then says whether both markers are seen and how big they are in the picture. `vsp run` writes
`positions.csv`, a report and check pictures into the output folder, and prints the report.

Tape needs three rough boxes. `vsp preview` draws a grid numbered in pixels of the full frame, so the boxes can
be read off the picture and typed into the `[tape]` table. Run the preview again until the white outlines
marked "found" sit on the tape:

![The preview picture](docs/preview.jpg)

## Setting up the targets and the camera

**Markers**

- Print the sheet at 100 % (actual size), on matt paper or matt sticker film. A glossy surface or laminate
  throws glare and the marker is lost. The bar on the sheet must measure 100 mm.
- Measure the black square on the print with calipers and put that number in the config as `size_mm`. The
  default sheet is 22 mm; `vsp markers --size-mm 25` makes another size.
- Cut on the thin lines. The white border is part of the marker.
- Fix one marker to the deck and the other to the part that moves, both flat on something rigid, both in the
  picture and clear of lines over the whole travel.
- The moving marker is the ruler. Its face must be parallel to the direction of travel, and it must not curl.
- What matters is the size in the picture: the black square should be at least 60 pixels across, and 100 or
  more is better. `vsp preview` prints the size, and `vsp run` warns below 60.
- Put the two markers as near the same distance from the camera as is practical. The reading is then less
  sensitive to the camera being nudged (see the limits below).

**Tape**

- A fixed stripe and a patch on the moving part, in strong colours that differ from each other and from
  everything around them. The 2022 setup, an orange stripe and a green patch, works.
- Stick the patch with its long side parallel to the stripe's. The tool measures the patch along the stripe
  and works out from the session how far the travel is from that direction, so the tapes need not lie exactly
  along the travel, but they should be parallel to each other.
- The patch's length is the ruler. Cut its ends square, measure it with calipers and put it in the config as
  `patch_width_mm`.
- Both ends of the patch should be visible over most of the travel. When one end is hidden the tool uses the
  other only if it can tell which one is hidden; otherwise the frame has no tape reading.

**Camera**

- Fixed to the deck so that it cannot move during the session, looking at the gauge as squarely as is
  practical, with the whole travel in view.
- Time-lapse stills every 0.5 to 2 seconds, or video. Keep the resolution high.
- Use the camera's ordinary colour setting, not a flat or log profile: the tool assumes an ordinary tone
  curve. Lock exposure and white balance if the camera allows it.
- Set the camera clock before the session. A known difference to the load-cell logger can be taken out with
  `clock_offset_s`.

## The dock test

The dock test is how the tool earns trust on the boat: the mast is set to positions measured by hand, and the
tool's readings are compared with them. The pass mark is every held position within 1 mm.

1. Print the markers and fix them as described above. Leave the tape in place too, so the two methods can be
   compared with each other.
2. Mount the camera and start recording. Do not touch it again until the test is over.
3. Set the mast gate to five positions that you can measure by hand and that span the travel, for example
   0, 10, 20, 30 and 40 mm. Hold each one still for at least 10 seconds, then go back through the same
   positions in reverse: nine holds in all. Write the positions down in the order they were held.
4. Copy the pictures to the computer and make a config (`vsp init dock.toml`, or start from
   [`examples/dock_test.toml`](examples/dock_test.toml)). List the positions in order:

   ```toml
   [calibration]
   holds_mm = [0.0, 10.0, 20.0, 30.0, 40.0, 30.0, 20.0, 10.0, 0.0]
   ```

5. Run `vsp preview dock.toml`, check the picture, then `vsp run dock.toml`.

The tool finds the holds itself (still for 5 seconds or more, within 0.3 mm) and pairs them with the list.
The end of the report then looks like this (from the synthetic dock test, whose positions are 2 to 38 mm):

```
KNOWN POSITIONS
  9 used.  Error at each, in mm:
      known    measured   tool's own scale   scale fitted to these
       2.00       2.00              +0.00   +0.00
      11.00      10.98              -0.02   -0.02
      ...
  Scale check: the known positions ask for a scale 0.04 % smaller than the tool's own, give or take 0.03 %.
  Applied: the tool's own scale.
  Worst error 0.02 mm against a tolerance of 1 mm: PASS
```

How to read it:

- **The tool's own scale** is the column that matters. The tool gets millimetres of travel from the size of the
  moving target, without help from the known positions. Only the zero is taken from them (their average), so
  the errors show scale and repeatability.
- **Scale check** says how far the known positions disagree with the tool's scale, and how well five positions
  can pin that down. A figure well outside its give-or-take, and bigger than your hand measurements can
  explain, points at the ruler: check `size_mm` against the print, that the moving marker is flat and parallel
  to the travel, and the camera's colour setting.
- **Out against back.** Each position is held twice. A difference between the two readings at the same
  position is play in the gauge or in how the position was set; the tool cannot tell which.
- **MARKERS AGAINST TAPE**, higher up in the report, compares the two methods frame by frame. They are
  independent rulers, so close agreement is good evidence for both.

`series.png` shows the whole test at a glance, with the known positions as dashed lines:

![Position through the synthetic dock test](docs/series.png)

`vsp run` exits with code 2 when the dock test fails or the known positions could not be used, so a script can
tell.

If something is off:

- *The number of holds found differs from the list.* The positions are then not applied, and the report says
  so. Compare the HOLDS table and `series.png` with your notes. Change `min_hold_s` or `hold_band_mm`, or name
  each position by its time with `[[calibration.point]]` tables.
- *The errors grow steadily with position.* That is a scale error. After checking the ruler as above,
  `fit_gain = true` applies the scale fitted to the known positions, and `gain = 1.004` (say) carries a
  correction over to later sessions.
- *The errors are scattered.* Look at the check pictures for those holds, and at whether the camera or a
  marker moved.

## A sailing session

1. With the camera running, hold the mast at one position you know for ten seconds, and note the time. This
   sets the zero for the session. It is needed every session, because the zero belongs to where the camera
   sits, not to the boat.
2. Make the config, as in [`examples/sailing_session.toml`](examples/sailing_session.toml):

   ```toml
   [input]
   frames = "2026-06-14_race2/*.JPG"
   clock_offset_s = -2.5            # camera clock minus logger clock was 2.5 s

   [markers]
   size_mm = 22.0

   [[calibration.point]]
   mm = 20.0
   start = "10:02:05"
   end = "10:02:15"
   ```

3. Run it, then look at the report (how many frames were read, what was dropped, any notes), at `series.png`
   and at the check pictures whose names end in `_check`.

Without a known position the tool still runs: positions are then relative to the start of the session.

## Putting position next to the load cells

`positions.csv` has a clock time for every frame, with `clock_offset_s` already added. With pandas:

```python
import pandas as pd

pos = pd.read_csv("out/positions.csv", parse_dates=["time"])
load = pd.read_csv("loadcells.csv", parse_dates=["time"])       # the logger's file, with its time column named "time"
for df in (pos, load):
    df["time"] = df["time"].astype("datetime64[ns]")            # both clocks in the same units

# for every load-cell sample, the position measured nearest to it in time (at most 1 s away)
both = pd.merge_asof(load.sort_values("time"), pos[["time", "position_mm", "method", "quality"]].sort_values("time"),
                     on="time", direction="nearest", tolerance=pd.Timedelta("1s"))
both.to_csv("load_and_position.csv", index=False)
```

## The config file

`vsp init` writes a starter file with every setting and a note beside each. Paths are taken relative to the
config file. Pixel positions are in the full frame, x across and y down. A misspelt setting is an error, with
the nearest real name suggested.

**`[input]`**

| Setting | Default | Meaning |
|---|---|---|
| `frames` | | Stills: a folder, or a pattern such as `"frames/*.JPG"`. Taken in file-name order. |
| `video` | | A video file, instead of `frames`. |
| `every_s` | 0 | Keep one frame every so many seconds. 0 keeps them all. |
| `interval_s` | | Seconds between stills, when the camera's timestamps are missing or wrong. |
| `clock_offset_s` | 0 | Added to every clock time, to line the camera up with another logger. |
| `start_time` | | Video only: the clock time of the first frame, such as `"2026-06-14 10:00:00"`. |

**`[output]`**

| Setting | Default | Meaning |
|---|---|---|
| `dir` | `"out"` | Folder for the results. |
| `overlays` | 12 | How many evenly spaced check pictures to write. Problem frames are added on top. 0 for none. |
| `plot` | true | Write `series.png`. |

**`[markers]`**

| Setting | Default | Meaning |
|---|---|---|
| `size_mm` | | Side of the black square, measured on the print. Required. |
| `fixed_id`, `moving_id` | 0, 1 | Which marker is on the deck and which on the moving part. |
| `dictionary` | `"4x4_50"` | The marker family. The sheet from `vsp markers` uses the same default. |
| `search` | whole frame | `[x0, y0, x1, y1]`: look for markers only inside this box. |
| `axis_deg` | from the session | Direction of travel in the picture. Only needed for a session with almost no travel. |

**`[tape]`** (leave the table out to use markers only)

| Setting | Default | Meaning |
|---|---|---|
| `stripe_box`, `patch_box` | | Rough boxes `[x0, y0, x1, y1]` around the fixed stripe and the moving patch on the sample frame. Required. |
| `search` | | Box that holds both tapes over the whole travel. Required. |
| `patch_width_mm` | | Length of the patch, end to end in the direction of the stripe. Required. |
| `sample_frame` | 1 | The frame the boxes were read from: a number (1 is the first) or a file name. |
| `stripe_length_mm` | | Optional. Only used for a cross-check line in the report. |
| `stripe_hue_tol`, `patch_hue_tol` | 7, 12 | How far the colour may stray from the sample, in degrees of hue. |
| `tilt_deg` | from the stripe | Angle of the tapes' long sides in the picture, for when the stripe's own angle should not be used. |

**`[measure]`**

| Setting | Default | Meaning |
|---|---|---|
| `prefer` | `"markers"` | Which method leads when both are set up. The other fills the frames it missed. |
| `invert` | false | Flip the direction that counts as positive. By default positive is to the right in the picture, or down if the travel is nearer vertical. |
| `gamma` | 2.2 | Tone curve of the camera. |
| `workers` | 0 | Frames measured at the same time. 0 uses the machine's cores, up to 8. |

**`[clean]`**

| Setting | Default | Meaning |
|---|---|---|
| `enabled` | true | Replace spikes and fill gaps. The untouched values stay in the `raw_mm` column either way. |
| `spike_mm` | 0.3 | A single reading this far from both its neighbours, on top of the noise, is a spike. |
| `max_gap` | 5 | Longest run of missing frames that is filled in. |
| `max_step_mm` | 0.5 | A gap is filled only where the readings before and after it differ by less than this. |

**`[calibration]`**

| Setting | Default | Meaning |
|---|---|---|
| `holds_mm` | | Known positions in the order they were held. `nan` skips a hold. |
| `min_hold_s` | 5 | How long the position must stay still to count as a hold. |
| `hold_band_mm` | 0.3 | How still: within this much either side of its level. |
| `tolerance_mm` | 1.0 | The pass mark for the dock test. |
| `fit_gain` | false | Apply the scale fitted to the known positions instead of the tool's own. |
| `gain` | | A scale correction carried over from an earlier dock test. |
| `[[calibration.point]]` | | One known position named by hand, with `mm`, `start` and `end`. Use these or `holds_mm`, not both. |

`start` and `end` of a point can be a clock time (`"10:02:05"`), a date and time, a frame's file name, or
seconds from the first frame as a plain number. Clock times are the times the tool shows: camera clock plus
`clock_offset_s`.

How the known positions are used:

- none: zero is the start of the session (the median of the first 10 readings);
- one: it sets the zero and nothing else;
- two or more, at least 1 mm apart: they set the zero, check the scale, give the PASS or FAIL, and set which
  direction is positive.

## What comes out

In the output folder:

| File | What it holds |
|---|---|
| `positions.csv` | One row per frame: `frame`, `time`, `t_s` (seconds from the first frame), `position_mm`, `raw_mm`, `method`, `quality`. |
| `holds.csv` | The stretches where the position was held still, with the known position and the error where one was given. |
| `report.txt` | The report that `vsp run` prints. `report.json` holds the same facts for a program. |
| `diagnostics.csv` | The numbers behind every frame: marker positions and sizes, tape edges, and every check as a 0 or 1 column. |
| `overlays/` | Check pictures. Names ending in `_check` are frames that were not read plainly. |
| `series.png` | Position against time, with the known positions marked. |
| `detections.npz` | What was found in every frame, kept so that a second run with different calibration or clean-up settings takes seconds. `vsp run --fresh` ignores it. |

`position_mm` is the cleaned series and `raw_mm` the reading of each frame on its own. `method` says where the
reading came from: `markers`, `tape`, `filled` (a short gap joined by a straight line) or `none`.

`quality` is `ok` for a plain reading from the leading method. Otherwise it lists why not:

| Word | Meaning |
|---|---|
| `no_fixed_marker`, `no_moving_marker` | That marker was not found in the frame. |
| `marker_size` | A marker's size did not fit the rest of the session (more than 2 % out), so it was not measured properly. |
| `marker_off_axis` | The moving marker was off the line of travel. |
| `marker_unrefined` | A marker's edges could not be measured finely, so OpenCV's rougher corners were used. The reading is kept. |
| `no_stripe`, `no_patch` | That piece of tape was not found. |
| `tape_off_track` | The patch was found off its track, so it was something else of the same colour. |
| `tape_no_reading` | The tape was found but gave no trustworthy reading, usually because an edge was hidden. |
| `stripe_end_hidden`, `patch_edge_hidden` | One end was hidden and the other was used. The reading is kept. |
| `spike` | The reading jumped away from both neighbours and was replaced by the line between them. |
| `filled` | The frame had no reading and was filled in from its neighbours. |
| `no_reading` | Nothing could be measured and the gap was too long, or the step across it too big, to fill. |

A frame read from the tape while markers lead says why the markers failed. In this check picture glare has
washed out the fixed marker, and the tape gave the reading:

![A frame read from the tape](docs/check_frame_glare.jpg)

## How it measures

**Markers.** OpenCV finds the markers and reads their IDs. Its corners are good to about a pixel and sit a
little inside the true corners, because a blurred black-to-white edge looks shifted towards the dark side in
an ordinary picture. On the synthetic frames that makes a marker look 0.7 to 0.9 % too small. So the tool
measures each side of the black square again in linear light, at many points along its length, fits a straight
line to each side and takes the corners where the lines cross.

The position is the centre of the moving marker minus the centre of the fixed one, so a shake of the whole
picture cancels. The direction of travel is found from the session. The scale along the travel comes from the
moving marker's own shape in every frame, and is allowed to change along the travel, as it does under a wide
lens. A frame whose marker is the wrong size or off the line of travel is dropped.

**Tape.** The colours are learned from the boxes on the sample frame. The picture is turned to level the
stripe, each tape is found in its own band, and its edges are located in linear light for the same reason as
above. The stripe gives the camera shake. The patch gives the position, and its known length gives the scale:
the tool finds the ruler that makes the patch the same length in millimetres wherever it is in the picture.
Either end of the patch then gives the position. If the two disagree by more than a pixel, something hides
one of them, and the frame is read from the other only when the hidden one is missing or clearly less sharp.
The patch need not travel exactly along the stripe: the slope of its track in the picture gives the angle
between the two, and the reading allows for it.

**Both.** One method leads, markers unless the config says otherwise. The other fills the frames it missed,
after being matched to it by a straight line on the frames where both gave a reading. The report says how
closely the two agree.

**Clean-up.** A single reading that jumps away from both its neighbours and comes straight back is replaced
by the line between them. Quick moves are left alone, because the allowance grows with how fast the series is
moving. Gaps of up to five frames are filled only where the readings either side agree to half a millimetre:
across a bigger step nobody knows when the move happened.

## How well it does on synthetic frames

There are no dock-test photos yet, so the tool has been scored on frames drawn by its own generator, where the
true position of every frame is known. The long benchmark is 5,306 frames of 2400 x 1300 pixels through a
fisheye lens, with the moving parts 30 mm further from the camera than the deck: 38 mm of travel in long holds
and quick moves, drifting exposure and white balance, moving shadows, glare, water drops, a rope across the
patch, passing objects, camera shake, lens blur, sensor noise and JPEG compression.

| Measured from | Frames with a reading | Scale error | Noise | Typical error (rms) | 95 % within | Worst |
|---|---|---|---|---|---|---|
| Markers and tape | 100 % (markers 5,050, tape 256) | +0.05 % | 0.008 mm | 0.008 mm | 0.013 mm | 0.14 mm |
| Markers only | 99.8 % (5,050 measured, 248 filled, 8 left empty) | +0.05 % | 0.008 mm | 0.011 mm | 0.014 mm | 0.11 mm |
| Tape only | 100 % (5,260 measured, 46 filled) | -0.04 % | 0.009 mm | 0.014 mm | 0.025 mm | 0.15 mm |

Errors are in travel, with the constant offset taken out. For markers and tape together, by what was going on
in the frame:

| Condition | Frames | Typical error (rms) | Worst |
|---|---|---|---|
| Clean | 2,671 | 0.008 mm | 0.014 mm |
| Shadow | 1,645 | 0.008 mm | 0.057 mm |
| Glare | 414 | 0.013 mm | 0.139 mm |
| Passing object | 126 | 0.016 mm | 0.139 mm |
| Water drops | 531 | 0.009 mm | 0.039 mm |
| Rope over the patch | 1,010 | 0.007 mm | 0.035 mm |
| Bad exposure | 22 | 0.010 mm | 0.035 mm |

The short dock test drawn at smaller sizes shows where the markers get too small. The size is that of the
moving marker's black square in the picture:

| Marker size | Scale error | Worst error at a known position | Frames with both markers found |
|---|---|---|---|
| 83 pixels | +0.03 % | 0.02 mm | 97 % |
| 66 pixels | +0.09 % | 0.03 mm | 97 % |
| 58 pixels | +0.16 % | 0.03 mm | 97 % |
| 49 pixels | +0.77 % | 0.15 mm | 91 % |
| 40 pixels | +1.06 % | 0.19 mm | 63 % |

To draw the benchmark again and score a run on it (about 2 GB of frames, and ten to fifteen minutes to draw
on four cores):

```
vsp synth bench --schedule bench --scale 1
vsp run bench/config.toml
vsp score bench/out bench/truth.json
```

These numbers show that the arithmetic is right and that it copes with what was drawn into the frames. They
do not show how the tool does on the boat. The frames are a model: there is no motion blur, the paper is
perfectly flat, and the camera's tone curve is exactly the one the tool assumes. The dock test is the proof.

## Limits to keep in mind

- **The zero belongs to the camera position.** If the two targets are at different distances from the
  camera, moving the camera shifts one against the other in the picture. In the synthetic scene, about a
  sixth of a sideways camera movement would show up as mast movement. A shake of the picture alone cancels;
  a camera that is knocked or remounted does not. Take one known position every session, and again after
  anything touches the camera. The scale does not depend on where the camera is.
- **The ruler must be right.** A 1 % error in `size_mm` or `patch_width_mm` is a 1 % error in travel. A
  moving marker that is curled, or tilted against the direction of travel, looks shorter than it is and makes
  the travel read long.
- **The tone curve matters a little.** With the tone curve wrong by 0.4 either way (`gamma` 1.8 or 2.6
  against a true 2.2) the markers read about 0.2 % too big or too small on the synthetic frames. The dock
  test's scale check shows this, and `gamma` or `gain` corrects it.
- **Tape is the weaker ruler.** Its length is harder to measure than a printed square, a hidden end can
  cost the frame, and a patch that is not parallel to the stripe reads short by the cosine of the angle
  between them (0.4 % at 5 degrees). Markers have none of these problems, because their own shape gives the
  scale in every direction.
- **A hidden edge cannot always be told from a real one.** When something as sharp as the tape's own edge
  covers one end of the patch, the tool gives no tape reading for the frame rather than guess.
- **Small targets.** Below about 60 pixels across, the markers' scale starts to drift and frames drop out.
- **Blur.** Motion blur and soft focus were not part of the tests. A hold is the best case; fast moves
  between holds may read less well in real pictures than in the synthetic ones.
- **Only single-frame spikes are removed.** Two or more bad readings in a row are left as they are, because
  nothing in the series says which to believe. The checks on size and position are what keep those rare.
- **Video times** are the frame number divided by the frame rate, so a video with an uneven frame rate will
  drift. Clock times need `start_time`.

## Commands

| Command | What it does |
|---|---|
| `vsp init [file]` | Write a starter config (default `vsp.toml`). `--force` overwrites. |
| `vsp markers` | Write a printable sheet. `-o` file (`.pdf` or `.png`), `--size-mm`, `--ids`, `--copies`, `--paper a4` or `letter`, `--dictionary`. |
| `vsp preview config` | Draw one frame with a pixel grid, the config's boxes and what was found. `--frame` takes a number or a file name, `-o` the picture to write. |
| `vsp run config` | Measure the session. `--fresh` detects again, `--no-overlays`, `--no-plot`, `--quiet`. |
| `vsp selftest` | Draw, measure and score a short synthetic dock test. `--scale`, `--keep folder`. |
| `vsp synth folder` | Draw a synthetic session with a known answer. `--schedule dock`, `bench` or `parked`, `--scale`, `--frames`, `--method`, `--interval`. |
| `vsp score run truth` | Compare a run on synthetic frames with the truth. `--json` also writes the numbers to a file. |

`vsp run` exits with 0 when all is well, 1 when the session could not be measured (the message says why), and
2 when the dock test failed or the known positions could not be used.

On four cores the benchmark's 5,306 frames take two to four minutes, depending on whether markers, tape or
both are measured.

## Working on the code

```
vsp/
  src/vsp/      the package: frames, markers, tape, measure, series, calibrate, pipeline, report, overlay,
                plot, sheet, synth, score, config, cli
  tests/        the test suite; it draws its own frames
  examples/     two example configs and a ready-made marker sheet
  docs/         pictures for this page
```

To run the tests:

```
pip install -e "./vsp[test]"
cd vsp
pytest
```

There are 172 tests and they take about a minute. They pass on Python 3.10 with OpenCV 4.10 and on
Python 3.13 with OpenCV 5.1. Most of them measure made-up detections or synthetic frames with a known answer,
so a change that makes the tool read differently shows up as a number, not as an opinion.
