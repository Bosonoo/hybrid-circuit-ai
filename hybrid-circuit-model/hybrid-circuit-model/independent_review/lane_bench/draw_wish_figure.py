"""Redraws results/draw_wish/cj1_drawn_shapes.png from the sample files (15 December 2026).

An illustration for CJ1, not a test. Reads samples_LF_LB_s1.txt and samples_LF_LB_s3.txt (written by
draw_wish_samples.py: the first wish of each kind to end, on streams the test does not use) and draws each wished
path as a grey band with each seed's ink over it. Plain matplotlib.

usage (from lane_bench/):  python -I -B draw_wish_figure.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

OUT = Path(__file__).resolve().parent / "results" / "draw_wish"
SETS = [("samples_LF_LB_s1.txt", "seed 1", "#1B6CA8", "-", "o"),
        ("samples_LF_LB_s3.txt", "seed 3", "#B8500F", (0, (4, 1.6)), "s")]


def read_samples(path):
    """{kind: [drawn right?, wished path (n, 2), [ink polylines]]}"""
    out, kind = {}, None
    pts = lambda s: np.array([[float(v) for v in p.split(",")] for p in s.split()])  # noqa: E731
    for ln in path.read_text().splitlines()[1:]:
        if ln.startswith("KIND "):
            t = ln.split()
            kind = t[1]
            out[kind] = [None if t[2] == "none" else ("right=1" in ln), None, []]
        elif ln.startswith("W "):
            out[kind][1] = pts(ln[2:])
        elif ln.startswith("D "):
            out[kind][2].append(pts(ln[2:]))
    return out


def main():
    data = [read_samples(OUT / s[0]) for s in SETS]
    kinds = list(data[0])
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "legend.fontsize": 8, "legend.frameon": False,
                         "savefig.dpi": 400, "savefig.bbox": "tight"})
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.9))
    span = max(np.ptp(np.vstack([d[k][1]] + d[k][2]), 0).max() for d in data for k in kinds) + 8.0
    for ax, kind in zip(axes.ravel(), kinds):
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(kind.replace("-", ", "), loc="left", pad=3)
        w = data[0][kind][1]
        allp = np.vstack([w] + data[0][kind][2] + data[1][kind][2])
        c = 0.5 * (allp.min(0) + allp.max(0))
        ax.plot(w[:, 0], w[:, 1], color="#C9C9C9", lw=5.5, solid_capstyle="round", solid_joinstyle="round", zorder=1)
        wrong = []
        for i, (_, label, col, ls, mk) in enumerate(SETS):
            right, _, d = data[i][kind]
            for line in d:
                ax.plot(line[:, 0], line[:, 1], color=col, lw=1.3, ls=ls, zorder=3 + i)
            if d:
                ax.plot(d[0][0, 0], d[0][0, 1], mk, ms=3.4, color=col, zorder=5 + i)
            if right is False:
                wrong.append(label)
        ax.set_xlim(c[0] - span / 2, c[0] + span / 2)
        ax.set_ylim(c[1] + span / 2, c[1] - span / 2)        # the canvas's y runs downward
        if wrong:
            ax.text(0.98, 0.02, " and ".join(wrong) + ": not drawn right", transform=ax.transAxes, ha="right",
                    va="bottom", color="#6B6B6B", fontsize=7)
    a0 = axes[0, 0]
    x0, y0 = a0.get_xlim()[0] + 2.0, a0.get_ylim()[0] - 2.0
    a0.plot([x0, x0 + 10.0], [y0, y0], color="black", lw=1.2, zorder=9)
    a0.text(x0 + 5.0, y0 - 1.2, "10 px", ha="center", va="bottom", fontsize=7)
    fig.legend(handles=[Line2D([], [], color="#C9C9C9", lw=5.5, label="wished path (hidden from the hand)")]
               + [Line2D([], [], color=col, lw=1.3, ls=ls, marker=mk, ms=3.4, markevery=[0], label=f"ink, {label}")
                  for _, label, col, ls, mk in SETS],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), columnspacing=2.0)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.11, wspace=0.04, hspace=0.16)
    fig.savefig(OUT / "cj1_drawn_shapes.png")
    print("wrote", OUT / "cj1_drawn_shapes.png")


if __name__ == "__main__":
    main()
