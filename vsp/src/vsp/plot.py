"""A picture of the session: position against time, with the known positions marked."""
from __future__ import annotations

import numpy as np

SURFACE = "#ffffff"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SERIES = "#257de0"


def write_plot(res, path):
    """Write series.png.  Returns None on success, or a sentence saying why no plot was written."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except Exception:
        return "No plot was written because matplotlib is not installed (pip install matplotlib)."
    fr = res.source.frames
    t = np.array([f.t for f in fr])
    span = float(t[-1] - t[0]) if len(t) > 1 else 1.0
    if span >= 7200:
        div, unit = 3600.0, "hours"
    elif span >= 180:
        div, unit = 60.0, "minutes"
    else:
        div, unit = 1.0, "seconds"
    x = t / div
    fig, ax = plt.subplots(figsize=(11, 4.4), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.plot(x, res.position, color=SERIES, linewidth=1.6, solid_joinstyle="round", solid_capstyle="round", zorder=3)
    handles = [Line2D([0], [0], color=SERIES, linewidth=1.6, label="measured")]
    cal = res.calibration
    if cal.points:
        for p in cal.points:
            ax.plot([t[p.first] / div, t[p.last] / div], [p.mm, p.mm], color=INK_2, linewidth=1.2, dashes=(4, 2.7), zorder=4)
        handles.append(Line2D([0], [0], color=INK_2, linewidth=1.2, dashes=(4, 2.7), label="known position"))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_2, labelsize=9, length=3, width=0.8, color=AXIS)
    start = fr[0].clock.strftime("%H:%M:%S") if fr[0].clock is not None else None
    ax.set_xlabel("%s from the first frame%s" % (unit, " (%s)" % start if start else ""), color=INK_2, fontsize=9)
    ax.set_ylabel("position, mm", color=INK_2, fontsize=9)
    ax.set_xlim(x[0], x[-1] if x[-1] > x[0] else x[0] + 1)
    ax.margins(y=0.08)
    n = len(fr)
    read = int(np.isfinite(res.position).sum())
    methods = " and ".join(k for k in ("markers", "tape") if k in res.series)
    fig.text(0.008, 0.965, "Position through the session", color=INK, fontsize=12, fontweight="bold", va="top")
    fig.text(0.008, 0.905, "%d frames, %d with a reading, measured from %s" % (n, read, methods), color=INK_2, fontsize=9, va="top")
    if len(handles) > 1:
        leg = ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.0, 1.16), ncol=2, frameon=False, fontsize=9,
                        handlelength=2.6, columnspacing=1.6)
        for txt in leg.get_texts():
            txt.set_color(INK_2)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.83, bottom=0.13)
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return None
