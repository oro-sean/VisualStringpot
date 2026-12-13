"""A printable sheet of markers at an exact size, with a bar to check the print scale."""
from __future__ import annotations

import cv2
from PIL import Image, ImageDraw, ImageFont

from .markers import cells_across, get_dictionary

PAPER_MM = {"a4": (210.0, 297.0), "letter": (215.9, 279.4)}
CELL_PX = 60                      # pixels per marker cell on the sheet, so every cell edge falls on a pixel edge
QUIET_CELLS = 2.0                 # white border kept around each black square, in cells


def _font(px):
    try:
        return ImageFont.load_default(size=px)
    except TypeError:             # Pillow before 10.1 has only a small fixed font
        return ImageFont.load_default()


def make_sheet(path, ids=(0, 1), size_mm=22.0, dictionary="4x4_50", copies=3, paper="a4"):
    """Write a marker sheet as PDF or PNG (chosen by the file name).  Returns facts about the sheet.

    The sheet is pure black and white at a whole number of pixels per marker cell, so the black
    square is exactly size_mm across when the sheet is printed at 100 %.
    """
    paper = paper.lower()
    if paper not in PAPER_MM:
        raise ValueError("paper must be one of %s" % ", ".join(PAPER_MM))
    if size_mm < 5 or size_mm > 120:
        raise ValueError("the marker size must be between 5 and 120 mm")
    if copies < 1:
        raise ValueError("copies must be at least 1")
    cells = cells_across(dictionary)
    dic = get_dictionary(dictionary)
    ids = [int(i) for i in ids]
    for mid in ids:
        if not 0 <= mid < len(dic.bytesList):
            raise ValueError("dictionary %s has no marker with ID %d (it has IDs 0 to %d)"
                             % (dictionary, mid, len(dic.bytesList) - 1))
    ppm = CELL_PX * cells / float(size_mm)                    # pixels per millimetre
    mm = lambda v: int(round(v * ppm))
    pw, ph = PAPER_MM[paper]
    W, H = mm(pw), mm(ph)
    page = Image.new("L", (W, H), 255)
    draw = ImageDraw.Draw(page)
    side = CELL_PX * cells
    quiet = int(round(QUIET_CELLS * CELL_PX))
    tile = side + 2 * quiet
    gap = mm(6)
    margin = mm(14)
    per_row = max(1, min(int(copies), (W - 2 * margin + gap) // (tile + gap)))
    big, small, tiny = _font(mm(4.2)), _font(mm(3.0)), _font(mm(2.0))
    line = max(2, mm(0.15))
    y = margin
    draw.text((margin, y), "vsp markers   %s   black square %g mm" % (dictionary, size_mm), fill=0, font=big)
    y += mm(9)
    roles = ["fixed: goes on the deck", "moving: goes on the part that moves"]
    drawn = []
    for k, mid in enumerate(ids):
        if y + mm(5.5) + tile + mm(52) > H:                   # keep room for the scale bar and the notes
            break
        role = roles[k] if k < len(roles) else ""
        draw.text((margin, y), "ID %d   %s" % (mid, role), fill=0, font=small)
        y += mm(5.5)
        img = Image.fromarray(cv2.aruco.generateImageMarker(dic, mid, side))
        for c in range(per_row):
            x = margin + c * (tile + gap)
            draw.rectangle([x, y, x + tile, y + tile], outline=0, width=line)      # cut line
            page.paste(img, (x + quiet, y + quiet))
            draw.text((x + mm(1.2), y + tile - mm(3.2)), "ID %d" % mid, fill=0, font=tiny)
        drawn.append(mid)
        y += tile + mm(7)
    if not drawn:
        raise ValueError("a marker of %g mm does not fit on %s paper with its border" % (size_mm, paper.upper()))
    # scale bar
    y += mm(3)
    bar = mm(100)
    draw.rectangle([margin, y, margin + bar, y + max(2, mm(0.4))], fill=0)
    for j in range(11):
        xt = margin + int(round(bar * j / 10.0))
        draw.rectangle([xt - 1, y - mm(2.5 if j % 5 == 0 else 1.5), xt + 1, y], fill=0)
    y += mm(2.5)
    notes = ["This bar must measure 100 mm. Print at 100 % (actual size), not 'fit to page'.",
             "Use matt paper or matt sticker film. Gloss or a glossy laminate throws glare and the marker is lost.",
             "Measure the black square on your print and put that number in the config as size_mm.",
             "Cut on the thin lines: the white border is part of the marker.",
             "Fix both markers flat, both in view over the whole travel, and as near the same distance",
             "from the camera as you can. The moving marker's size is the ruler, so it must not curl."]
    for ln in notes:
        draw.text((margin, y), ln, fill=0, font=small)
        y += mm(4.6)
    bw = page.point(lambda v: 255 if v >= 128 else 0).convert("1")
    dpi = ppm * 25.4
    if str(path).lower().endswith(".png"):
        bw.save(path, dpi=(dpi, dpi))
    elif str(path).lower().endswith(".pdf"):
        bw.save(path, "PDF", resolution=dpi)
    else:
        raise ValueError("the sheet is written as .pdf or .png; %r is neither" % str(path))
    return dict(path=str(path), paper=paper, ids=drawn, left_out=[i for i in ids if i not in drawn],
                size_mm=float(size_mm), copies=int(per_row), pixels_per_mm=float(ppm), page_px=(W, H), marker_px=side)
