"""Draws results/circuit_state/cs1_state_by_stream_length.png from CS1's digest. It reads and draws; it scores nothing.

  python -I -B circuit_state_figure.py [--digest results/circuit_state/digest.txt] [--out <png>]

Each point is one training seed; the line joins the mean of the three seeds. Networks practised on streams of 32
beats (grey band) and were tested on streams eight times as long. The dashed line is the score of guessing.

Written 15 December 2026 by Claude (an AI assistant made by Anthropic).
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
TASKS, ARMS, SEEDS = ("LATEST", "TOGGLE", "COUNT3", "SHELL"), ("G", "L", "LF"), (1, 2, 3)
BANDS = ("1-32", "33-64", "65-128", "129-256")
CHANCE = {"LATEST": 20.0, "TOGGLE": 50.0, "COUNT3": 100 / 3, "SHELL": 100 / 3}
COL = {"G": "#6B6B6B", "L": "#C45A00", "LF": "#1F5FA8"}
MK = {"G": "D", "L": "s", "LF": "o"}
NAME = {"G": "ordinary network (GRU)", "L": "circuit as it is", "LF": "circuit with an inner loop"}
TITLE = {"LATEST": "Last value (control)", "TOGGLE": "A flipping bit", "COUNT3": "A count round three",
         "SHELL": "Cup hiding the ball"}


def read(digest):
    R = {}
    for ln in Path(digest).read_text().split("\n")[5:]:
        p = ln.split()
        if len(p) >= 11 and p[0] in TASKS and p[1] in ARMS:
            R[(p[0], p[1], int(p[2]))] = [float(x) for x in p[5:9]]
    return R


def draw(R, out, headline):
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
        "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
    })
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 3.05), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.99, top=0.675, bottom=0.275, wspace=0.07)
    x = np.arange(4)
    for ax, t in zip(axes, TASKS):
        ax.axvspan(-0.5, 0.5, color="#EDEDED", zorder=0)
        ax.axhline(CHANCE[t], color="#9A9A9A", lw=0.8, ls=(0, (3, 2)), zorder=1)
        for a, dx in (("G", -0.12), ("L", 0.0), ("LF", 0.12)):
            if not all((t, a, s) in R for s in SEEDS):
                continue
            vals = np.array([R[(t, a, s)] for s in SEEDS])
            ax.plot(x + dx, vals.mean(0), color=COL[a], lw=1.1, zorder=3)
            for row in vals:
                ax.plot(x + dx, row, ls="none", marker=MK[a], ms=3.4, mfc=COL[a], mec="white", mew=0.3, zorder=4)
        ax.set_title(TITLE[t])
        ax.set_xticks(x)
        ax.set_xticklabels(BANDS)
        ax.set_xlim(-0.5, 3.5)
        ax.set_ylim(-4, 104)
        ax.text(3.45, CHANCE[t] - 3.0, "chance", ha="right", va="top", color="#6B6B6B", fontsize=7)
    axes[0].set_ylabel("Beats with the right state (%)")
    axes[0].set_yticks(range(0, 101, 20))
    fig.text(0.54, 0.135, "Beat within the stream (grey band: the lengths practised)", ha="center", va="center",
             fontsize=9)
    fig.text(0.012, 0.985, headline, ha="left", va="top", fontsize=9, linespacing=1.3)
    handles = [Line2D([], [], color=COL[a], lw=1.1, marker=MK[a], ms=3.6, mfc=COL[a], mec="white", mew=0.3)
               for a in ARMS]
    fig.legend(handles, [NAME[a] for a in ARMS], loc="lower left", bbox_to_anchor=(0.075, -0.012), ncol=3,
               columnspacing=1.8, handletextpad=0.5)
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {Path(out).name} from {len(R)} runs")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--digest", type=Path, default=HERE / "results" / "circuit_state" / "digest.txt")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "circuit_state" / "cs1_state_by_stream_length.png")
    ap.add_argument("--headline", default="Where the next state depends on the last one, the plain circuit drops to "
                    "chance\nbeyond the lengths it practised. An inner loop keeps the bit and the count;\nit did not "
                    "learn the cups in 2,000 updates.")
    a = ap.parse_args()
    draw(read(a.digest), a.out, a.headline)
