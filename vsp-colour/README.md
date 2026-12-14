# vsp-colour: the colour segmentation version

`vsp-colour` reads mast gate travel from GoPro stills of the same two targets the 2022 notebooks used: a fixed
orange stripe and a green patch on the part that moves. Like the notebooks, it finds them by clustering colours.
It is a revision of `vSp_V1.1.ipynb` that keeps that method and fixes what the reviews found wrong with it. No
printed markers are needed.

The notebooks in the folder above are left as they were.

## What changed from V1.1, and why

| V1.1 | This version | Why |
|---|---|---|
| Every photo shrunk 10 times on each side (about 1 mm per pixel) and the whole session held in memory | Full resolution, one frame at a time | The ends of the tapes can be placed to a fraction of a full-size pixel, and memory does not grow with the session |
| FAISS k-means re-run over the whole session, adding clusters until one is about the size of the stripe | k-means (OpenCV) learned once from a few frames spread over the session, then every frame labelled by its nearest cluster | Re-clustering could end with one cluster covering the whole picture, or a mixed cluster for the patch. One frame no longer changes another's result |
| The stripe and dot clusters picked by size and by a typed-in colour, with the dot picked by hand when that failed | Picked from the pixels inside a rough box around each tape on one sample frame | The pick no longer depends on cluster sizes or a guessed colour |
| r-g chromaticity, with each photo shifted by the colour of its first stripe pixel (`norm_to_target`) | r-g chromaticity of linear light plus a little brightness, no per-photo shift | Chromaticity is what makes shade harmless. The per-photo shift used the colour of one pixel, not the stripe's mean |
| PCA on all frames' pixels together, projecting on the wrong axis of the PCA matrix, with pooled outlier removal | The stripe's tilt from its own outline (median over the learn frames), the picture turned level, and nothing removed from the pooled pixels | The wrong axis shortened tilted stripes; pooled outlier removal deleted the patch whenever it was far from where it usually sat |
| Ends from a histogram of pixel counts, which needed a stray pixel beyond the far end and returned NaN when frames tied | Ends where the colour along the tape is half tape and half background, in linear light, to a fraction of a pixel | This point does not move with blur, exposure or shade |
| The stripe's length as the ruler | The patch's length as the ruler (the stripe's is still an option) | The patch moves with the mast, so it is at the right distance from the camera. In the benchmark the stripe ruler read about 12 % short |
| FFT filter, then rolling mean | Single-frame spikes replaced by a running median, short gaps filled, the raw value kept beside the clean one | The FFT step flattened real moves and added ripple |
| Final mm line raised a TypeError, so no calibrated output | `positions.csv` in mm, a report, check pictures and a plot | |

## Install

Python 3.11 or newer. From the top folder of this repository:

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install "./vsp-colour[plot]"
```

This installs NumPy, OpenCV (headless) and Pillow, plus matplotlib for the plot.

## Use

```
vsp-colour init session.toml       # a starter config with every setting explained
vsp-colour learn session.toml      # learn the colours and check the boxes on the sample frame (seconds)
vsp-colour run session.toml        # measure every frame
```

1. Copy the photos into a folder and run `vsp-colour init`. In the config, set `frames` to the photos, then:
   - `region.crop`: a box, in pixels of the full photo, that holds both tapes over the whole travel with a
     margin. Everything outside it is ignored.
   - `stripe.box` and `patch.box`: rough boxes around each tape on the sample frame (the first photo, unless
     `sample_frame` says otherwise). They only need to hold mostly tape.
   - `patch.length_mm`: the patch's length along the stripe, measured with calipers. This is the ruler.
2. Run `vsp-colour learn`. It writes `out/learn.jpg`: on the left, the sample frame with a grid numbered in
   full-photo pixels and your boxes; on the right, the colour clusters, with the stripe's drawn blue and the
   patch's magenta. Adjust the boxes until the blue and magenta areas are just the two tapes.
   `out/learn_check.jpg` shows the ends it found on the sample frame.
3. Run `vsp-colour run`. It writes into the output folder:
   - `positions.csv`: one row per photo (columns below)
   - `report.txt`: counts, the scale, and the known-position check
   - `series.png`: the session at a glance
   - `check/`: check pictures every `check_every` frames, plus frames that could not be read cleanly
   - `colours.json`: the learned clusters, for the record

### positions.csv

| Column | Meaning |
|---|---|
| `time` | Capture time from the photo (EXIF), minus `clock_offset_s` |
| `quality` | `ok`; `one_end` (one end of the patch hidden, the other end and the patch's length used); `no_stripe` (stripe not seen, its usual place used); `spike` (replaced by the running median); `filled` (a short gap, filled by a straight line); `length_off` (both ends seen but the length is wrong and it cannot tell which end; no reading); `missing` |
| `position_mm` | The cleaned position, calibrated |
| `raw_mm` | The same before spike removal and gap filling |
| `offset_px` | Patch centre minus stripe centre, in levelled pixels |
| others | Centres, lengths and ends in pixels of the levelled picture |

### Zero and scale

With no known positions, `position_mm` is the distance from the stripe's centre to the patch's centre along the
stripe. To read the mast position, hold it at a known position for a few seconds while recording, and list it:

```toml
[calibration]
known = [ { time = "2026-06-14 10:02:30", mm = 0.0 } ]
```

One known position sets the zero. Two or more also check the scale: the report says how far the known positions
disagree with the patch ruler. `fit_gain = true` uses the scale fitted to them instead.

## How it works, frame by frame

1. **Learn once.** k-means on a few frames spread over the session (8 clusters by default), in r-g chromaticity
   of linear light plus a little brightness. The stripe's clusters are the most colourful clusters inside the
   stripe box, plus any other cluster of the same hue (the same tape in shade or glare). The same for the patch.
   The stripe's tilt comes from the principal axis of its outline.
2. **Level and segment.** Each frame is cropped, turned so the stripe is level, and labelled by nearest cluster
   inside a search band for each tape. The largest blob is the tape; one much smaller or the wrong height is
   not used.
3. **Place the ends.** Along the middle half of the tape's height, the colour of each column is written as a
   mix of the tape's colour (taken just inside that end) and the background's (just outside it, where the
   colour goes flat). The end is where the mix is half and half, interpolated between columns. A dark line
   across the middle of the tape, or a shadow edge, does not move the ends. If the colour edge is well inside
   the tape's outline, something lies across that end, and it is not used.
4. **Pixels to mm.** The patch's length in pixels is fitted as a straight line against where it is along the
   stripe (it grows or shrinks across a wide-angle picture), and mm are the integral of patch length in mm over
   patch length in pixels. When one end is hidden, the other end and the fitted length give the centre. When
   both ends are found but the length is wrong, the end whose background is darker than usual, compared with
   the other end, is taken as hidden.
5. **Clean.** A reading that is away from the running median of 5 and from both its neighbours by more than
   0.5 mm is replaced; gaps up to 3 s are filled. The raw value stays in the CSV.

## Checked so far

**Unit and end-to-end tests** (`pytest` in this folder, 35 tests): a drawn scene with a known answer, blurred
in linear light, with shade, a rope across the patch and missing tapes.

**The synthetic benchmark** from the second assessment: the same 5,306 frames (orange stripe and green patch
seen through a wide-angle lens, the patch 30 mm further from the camera than the stripe, travel 1 to 39 mm,
with shade, glare, an occluder, droplets and a rope across the travel). Errors are against the true travel
after a straight-line fit, the same treatment for every row; "own scale" fits the zero only.

| Method | Scale before calibration | RMS error | RMS, own scale | Worst | Readings more than 1 mm out | No reading |
|---|---|---|---|---|---|---|
| **vsp-colour, cleaned** | -0.5 % | **0.04 mm** | 0.07 mm | 0.57 mm | 0 % | 0 % |
| vsp-colour, raw (before spike removal) | -0.5 % | 0.50 mm | 0.50 mm | 22 mm | 0.28 % | 0.28 % |
| V1.1 best case, 5-sample median | -12.4 % | 0.91 mm | | 2.7 mm | 26.7 % | 0 % |
| Benchmark colour edges, patch ruler | -1.6 % | 0.06 mm | | 1.3 mm | 0.02 % | 0.53 % |
| Printed markers, marker ruler (PR 1's main method) | +0.9 % | 0.02 mm | | 0.52 mm | 0 % | 4.8 % |

All 19 raw readings more than 1 mm out were caught as spikes. 4,761 frames were read with both ends of both
tapes, 460 with one end of the patch hidden (mostly by the rope), 51 with the stripe hidden. It took 2 min 40 s
on 4 cores (0.1 s of CPU per frame). Synthetic frames are best cases: they rank methods, they are not field
results.

**Real photos: not yet.** The tool has not seen a real GoPro frame. The first real check is a session where the
mast is held at positions measured by hand; list them under `[calibration] known` and read the report.

## Limits

- Tapes that are not strongly coloured, or a background of the same colour inside the search band, will not
  segment cleanly. `learn.jpg` shows this before a long run.
- The method assumes the camera's ordinary tone curve (gamma about 2.2, `measure.gamma`). A flat or log
  profile will bias the ends a little.
- The patch should stay parallel to the stripe. A patch that turns as it moves changes its length in the
  picture and so the scale.
- Glare that washes a tape out to white loses those frames; they show as `missing` or `spike`.
- The camera must not move during a session. A small knock is cancelled because positions are measured from
  the stripe, but a change of distance or angle changes the scale.
