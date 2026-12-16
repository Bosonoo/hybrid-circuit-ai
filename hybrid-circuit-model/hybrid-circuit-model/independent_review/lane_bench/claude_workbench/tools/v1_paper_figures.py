#!/usr/bin/env python3
"""The figures of the paper on V1, drawn from the result files in this repository.

Written by Claude (an AI assistant made by Anthropic) on 16 December 2026. It trains nothing and runs no network.
Every number it plots is read from a file that is in the repository:

  results/circuit_v1/run2/CF_s{1,2,3}.json     V1's three seeds: the tests and the practice log
  claude_workbench/counts/v1_anatomy_s1.json   each layer's time constants (tools/v1_anatomy.py)
  results/circuit_lang6/digest.txt             the link test at a million numbers (C, CH, CF, CFH; links wiped)
  results/circuit_lang5/digest.txt             the three inserted parts (CA, CT, CM)
  pass_marks_cl3_cascade_parts.txt             the GRU of the same size (its result table)
  pass_marks_cl4_practice_window.txt           the cascade on stretches four times as long (its result table)

usage, from anywhere:
  python -I -B v1_paper_figures.py --out FOLDER

It writes six PNG files, each 7.2 inches wide at 400 dots an inch:
  v1_fig1_architecture.png   v1_fig2_time_constants.png   v1_fig3_training.png
  v1_fig4_bar.png            v1_fig5_distance.png         v1_fig6_what_remembers.png
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

LB = Path(__file__).resolve().parents[2]          # .../independent_review/lane_bench
WIDE = 7.2                                        # inches: a full page width
BLUE, ORANGE, RED, GREY, DARK = "#1f5f8b", "#b35806", "#c0392b", "#6b6b6b", "#222222"
SEED_MARK = {1: "o", 2: "s", 3: "^"}


def style():
    """Plain matplotlib settings: open frame, three text sizes (9, 8, 7), ticks outward, no legend frame."""
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titleweight": "normal", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.grid": False,
    })


# ------------------------------------------------------------------------------------------------ the data
def load():
    d = {"seeds": {s: json.loads((LB / "results" / "circuit_v1" / "run2" / f"CF_s{s}.json").read_text())
                   for s in (1, 2, 3)},
         "anatomy": json.loads((LB / "claude_workbench" / "counts" / "v1_anatomy_s1.json").read_text())}
    arms = {}
    for line in (LB / "results" / "circuit_lang6" / "digest.txt").read_text().splitlines():
        m = re.match(r"^(C|CH|CF|CFH)\s+([123])\s+(.*)$", line)
        if m and "|" in line:
            cols = [c.split() for c in line.split("|")]
            arms.setdefault(m.group(1), {})[int(m.group(2))] = float(cols[1][0])
            if m.group(1) == "CF":
                arms.setdefault("CF wiped", {})[int(m.group(2))] = float(cols[3][0])
    for line in (LB / "results" / "circuit_lang5" / "digest.txt").read_text().splitlines():
        m = re.match(r"^(CA|CT|CM)\s+([123])\s+", line)
        if m and line.count("|") >= 4:
            arms.setdefault(m.group(1), {})[int(m.group(2))] = float(line.split("|")[2].split()[0])
    t3 = (LB / "pass_marks_cl3_cascade_parts.txt").read_text()
    m = re.search(r"^\s*GRU\s+([\d.]+) \([\d.]+\)\s+([\d.]+) \([\d.]+\)\s+([\d.]+) \([\d.]+\)\s+mean ([\d.]+)", t3, re.M)
    arms["GRU"] = {s: float(m.group(s)) for s in (1, 2, 3)}
    t4 = (LB / "pass_marks_cl4_practice_window.txt").read_text()
    m = re.search(r"W1\s+told: W1024 ([\d.]+), ([\d.]+), ([\d.]+) against W256", t4)
    arms["C long"] = {s: float(m.group(s)) for s in (1, 2, 3)}
    for a, v in arms.items():
        assert sorted(v) == [1, 2, 3], (a, v)
    d["arms"] = arms
    return d


# ------------------------------------------------------------------------------------------------ figure 1
def fig_architecture(d):
    an = d["anatomy"]
    W, V = an["cells_a_layer"], an["symbols"]
    lk = an["links"]
    n_links = lk["heads"] * lk["key_lines"] * lk["value_lines"]
    n_cells = sum(v for k, v in an["state"].items() if k.startswith("v"))
    fig, ax = plt.subplots(figsize=(WIDE, 3.9))
    fig.subplots_adjust(left=0.005, right=0.995, bottom=0.01, top=0.99)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 55)
    ax.axis("off")
    yb, h = 28.0, 9.0                                              # the row of cascade boxes: bottom, height
    boxes = [("lanes", 3.0, 11.0, f"{V} lanes", "one a symbol"), ("L1", 18.0, 12.0, "Layer 1", f"{W} cells"),
             ("L2", 34.0, 12.0, "Layer 2", f"{W} cells"), ("L3", 56.0, 12.0, "Layer 3", f"{W} cells"),
             ("L4", 72.0, 12.0, "Layer 4", f"{W} cells"), ("out", 88.0, 11.0, f"{V} output", "cells")]
    mid = {}
    for name, x, w, l1, l2 in boxes:
        ax.add_patch(FancyBboxPatch((x, yb), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc="#e6edf3", ec=BLUE, lw=1.0))
        ax.text(x + w / 2, yb + h * 0.64, l1, ha="center", va="center", fontsize=9, color=DARK)
        ax.text(x + w / 2, yb + h * 0.28, l2, ha="center", va="center", fontsize=8, color=DARK)
        mid[name] = (x + w / 2, x, x + w)
    order = [b[0] for b in boxes]
    for i, a in enumerate(order):                                  # every part reads every part before it
        for j in range(i + 1, len(order)):
            b = order[j]
            xa = mid[a][0] + 0.8 + 0.9 * (j - i)
            xb = mid[b][0] - 0.8 - 0.9 * (j - i)
            ax.add_patch(FancyArrowPatch((xa, yb + h), (xb, yb + h), connectionstyle="arc3,rad=-0.36",
                                         arrowstyle="-|>", mutation_scale=5, lw=0.6, color=GREY, alpha=0.75))
    ax.text(50, 54.5, "Every part reads the lanes and every layer before it, through gates. No cell reads its own layer.",
            ha="center", va="top", fontsize=8, color=DARK)
    # the bank
    bx, bw, by, bh = 31.0, 40.0, 5.5, 12.5
    ax.add_patch(FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0,rounding_size=1.2", fc="#fbe9d2", ec=ORANGE, lw=1.3))
    gx0, gx1, gy0, gy1 = bx + 2.0, bx + 10.5, by + 2.0, by + bh - 2.0
    for k in range(6):
        y = gy0 + (gy1 - gy0) * k / 5
        ax.plot([gx0, gx1], [y, y], color=ORANGE, lw=0.7)
    for k in range(6):
        x = gx0 + (gx1 - gx0) * k / 5
        ax.plot([x, x], [gy0, gy1], color=ORANGE, lw=0.7)
        ax.plot([x] * 6, [gy0 + (gy1 - gy0) * q / 5 for q in range(6)], ls="none", marker="o", ms=1.8, color=ORANGE)
    ax.text(bx + 12.5, by + bh * 0.76, "Bank of links that remember", ha="left", va="center", fontsize=9, color=DARK)
    ax.text(bx + 12.5, by + bh * 0.47, f"{lk['heads']} heads, each {lk['key_lines']} key lines", ha="left", va="center",
            fontsize=8, color=DARK)
    ax.text(bx + 12.5, by + bh * 0.20, f"\u00d7 {lk['value_lines']} value lines: {n_links:,} links", ha="left", va="center",
            fontsize=8, color=DARK)
    arrow = dict(arrowstyle="-|>", mutation_scale=6, lw=0.9, color=ORANGE)
    top = by + bh
    for (x0, x1) in ((mid["lanes"][2] - 1.5, bx + 2.5), (mid["L1"][0], bx + 6.0), (mid["L2"][0], bx + 9.5)):   # into the bank
        ax.add_patch(FancyArrowPatch((x0, yb), (x1, top), connectionstyle="arc3,rad=0.0", **arrow))
    for (x0, x1) in ((bx + bw - 12.0, mid["L3"][0]), (bx + bw - 6.5, mid["L4"][0] - 2.0), (bx + bw - 2.0, mid["out"][1] + 2.5)):
        ax.add_patch(FancyArrowPatch((x0, top), (x1, yb), connectionstyle="arc3,rad=0.0", **arrow))            # out of it
    ax.text(14.5, 11.5, "the character and\nlayers 1 and 2 set the keys,\nthe values and the write strength", ha="center",
            va="center", fontsize=8, color=DARK)
    ax.text(86.0, 11.0, f"{lk['outputs']} outputs, read by\nlayers 3 and 4 and\nthe output cells", ha="center", va="center",
            fontsize=8, color=DARK)
    # in and out
    ax.add_patch(FancyArrowPatch((0.2, yb + h / 2), (3.0, yb + h / 2), arrowstyle="-|>", mutation_scale=6, lw=0.9, color=DARK))
    ax.add_patch(FancyArrowPatch((99.0, yb + h / 2), (99.9, yb + h / 2), arrowstyle="-|>", mutation_scale=6, lw=0.9,
                                 color=DARK))
    ax.text(0.3, yb - 1.2, "one character\nevery 20 ms", ha="left", va="top", fontsize=8, color=DARK)
    ax.text(99.8, yb - 1.2, "the next\ncharacter", ha="right", va="top", fontsize=8, color=DARK)
    ax.text(0.3, 0.6, f"The state: {n_cells:,} cell voltages, {n_links:,} link voltages and {an['state']['lkey']} key "
                      f"activities, {an['state_total']:,} numbers in all.", ha="left", va="bottom", fontsize=8, color=DARK)
    return fig


# ------------------------------------------------------------------------------------------------ figure 2
def fig_time_constants(d):
    tc = d["anatomy"]["time_constants"]
    names = ["input lanes", "layer 1", "layer 2", "layer 3", "layer 4", "output cells"]
    shown = ["Input lanes", "Layer 1", "Layer 2", "Layer 3", "Layer 4", "Output cells"]
    fig, ax = plt.subplots(figsize=(WIDE, 2.7), layout="constrained")
    for i, nm in enumerate(names):
        p5, p25, p50, p75, p95 = tc[nm]["tau_s_p5_p25_p50_p75_p95"]
        y = len(names) - 1 - i
        ax.plot([p5, p95], [y, y], color=BLUE, lw=1.0, solid_capstyle="butt")
        ax.plot([p25, p75], [y, y], color=BLUE, lw=5.0, solid_capstyle="butt", alpha=0.55)
        ax.plot([p50], [y], marker="o", ms=5, mfc="white", mec=DARK, mew=1.1, ls="none", zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(3e-5, 3e3)
    ticks = [1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["0.1 ms", "1 ms", "10 ms", "0.1 s", "1 s", "10 s", "100 s", "1,000 s"])
    ax.minorticks_off()
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(shown[::-1], fontsize=8)
    ax.set_ylim(-0.6, len(names) - 0.4)
    for x, lab in ((d["anatomy"]["time"]["dt_s"], "one step, 5 ms"), (d["anatomy"]["time"]["beat_s"], "one beat, 20 ms")):
        ax.axvline(x, color=GREY, lw=0.7, ls=(0, (3, 2)), zorder=0)
    ax.text(d["anatomy"]["time"]["dt_s"] * 0.86, len(names) - 0.45, "one step, 5 ms", ha="right", va="top", fontsize=8,
            color=GREY)
    ax.text(d["anatomy"]["time"]["beat_s"] * 1.16, len(names) - 0.45, "one beat, 20 ms", ha="left", va="top", fontsize=8,
            color=GREY)
    ax.set_xlabel("A cell's time constant while V1 reads (log scale)")
    ax.set_title("V1's cells run at time constants from a tenth of a millisecond to minutes")
    key = [Line2D([], [], marker="o", ms=5, mfc="white", mec=DARK, mew=1.1, ls="none", label="median"),
           Line2D([], [], color=BLUE, lw=5.0, alpha=0.55, label="middle half of cell-steps"),
           Line2D([], [], color=BLUE, lw=1.0, label="5th to 95th percentile")]
    ax.legend(handles=key, loc="lower right", handlelength=1.6, borderaxespad=0.2)
    return fig


# ------------------------------------------------------------------------------------------------ figure 3
def fig_training(d):
    fig, ax = plt.subplots(figsize=(WIDE, 2.8), layout="constrained")
    ups = [e["update"] for e in d["seeds"][1]["log"]]
    mean = [sum(d["seeds"][s]["log"][i]["bits"] for s in (1, 2, 3)) / 3 for i in range(len(ups))]
    for s in (1, 2, 3):
        ax.plot(ups, [e["bits"] for e in d["seeds"][s]["log"]], color=BLUE, lw=0.6, alpha=0.45)
    ax.plot(ups, mean, color=BLUE, lw=1.4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(90, 62000)
    ax.set_ylim(0.12, 2.2)
    ax.set_xticks([100, 300, 1000, 3000, 10000, 28000, 56000])
    ax.set_xticklabels(["100", "300", "1k", "3k", "10k", "28k", "56k"])
    ax.set_yticks([0.15, 0.2, 0.3, 0.5, 1.0, 2.0])
    ax.set_yticklabels(["0.15", "0.2", "0.3", "0.5", "1", "2"])
    ax.minorticks_off()
    test = sum(d["seeds"][s]["fresh"]["bits"] for s in (1, 2, 3)) / 3
    ax.plot([56000], [test], marker="D", ms=5, ls="none", mfc=ORANGE, mec=ORANGE, zorder=4)
    ax.annotate(f"the finished networks on\nfresh test sessions: {test:.3f}", xy=(56000, test), xytext=(30000, 0.33),
                ha="right", va="bottom", fontsize=8, color=ORANGE,
                arrowprops=dict(arrowstyle="-", lw=0.6, color=ORANGE, shrinkA=1, shrinkB=2))
    ax.text(330, mean[2] * 1.12, "mean of three seeds (thin lines: each seed)", ha="left", va="bottom", fontsize=8, color=BLUE)
    ax.set_xlabel("Update (log scale); one update is 64 readers of 256 characters")
    ax.set_ylabel("Bits a character in practice\n(lower = better)")
    ax.set_title("Most of the loss falls in the first 300 of 56,000 updates")
    return fig


# ------------------------------------------------------------------------------------------------ figure 4
def _seed_points(ax, y, vals, bar=None):
    for k, s in enumerate((1, 2, 3)):
        v = vals[s]
        miss = bar is not None and v < bar
        ax.plot([v], [y + (k - 1) * 0.17], marker=SEED_MARK[s], ms=5.2, ls="none", mfc="white" if miss else BLUE,
                mec=RED if miss else BLUE, mew=1.2, zorder=3)


def fig_bar(d):
    S = d["seeds"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDE, 3.2), layout="constrained")
    fig.get_layout_engine().set(wspace=0.06)
    rows = [("Told", lambda r: r["fresh"]["told"], 75), ("Told, 11 turns\nor more later", lambda r: r["fresh"]["gap"]["11+"], 50),
            ("\"I don't know.\"\nwhen not told", lambda r: r["fresh"]["untold"], 90),
            ("Sessions of\n30 to 48 turns", lambda r: r["long"]["told"], 60),
            ("Draws a\nnamed picture", lambda r: r["fresh"]["draw"]["outright"], 90),
            ("Redraws after\na correction", lambda r: r["fresh"]["draw"]["told_after_change"], 90)]
    n = len(rows)
    for i, (lab, f, bar) in enumerate(rows):
        y = n - 1 - i
        a.plot([bar, bar], [y - 0.36, y + 0.36], color=DARK, lw=1.6, solid_capstyle="butt", zorder=2)
        _seed_points(a, y, {s: f(S[s]) for s in (1, 2, 3)}, bar)
    a.set_yticks(range(n))
    a.set_yticklabels([r[0] for r in rows][::-1], fontsize=8)
    a.set_ylim(-0.7, n - 0.3)
    a.set_xlim(40, 101.5)
    a.set_xticks([40, 50, 60, 70, 80, 90, 100])
    a.set_xlabel("Replies right in 100")
    a.set_title("Talk clears the bar; drawing misses")
    key = [Line2D([], [], color=DARK, lw=1.6, label="the bar"),
           Line2D([], [], marker="o", ms=5.2, ls="none", mfc=BLUE, mec=BLUE, mew=1.2, label="seed 1"),
           Line2D([], [], marker="s", ms=5.2, ls="none", mfc=BLUE, mec=BLUE, mew=1.2, label="seed 2"),
           Line2D([], [], marker="^", ms=5.2, ls="none", mfc=BLUE, mec=BLUE, mew=1.2, label="seed 3"),
           Line2D([], [], marker="o", ms=5.2, ls="none", mfc="white", mec=RED, mew=1.2, label="under the bar")]
    fig.legend(handles=key, loc="outside lower center", ncols=5, handlelength=1.2, columnspacing=1.6)
    rows_b = [("Practised,\nnamed", "outright_old"), ("Practised,\nfrom memory", "told_old"),
              ("Never practised,\nnamed", "outright_new"), ("Never practised,\nfrom memory", "told_new")]
    for i, (lab, k) in enumerate(rows_b):
        _seed_points(b, len(rows_b) - 1 - i, {s: S[s]["fresh"]["draw"][k] for s in (1, 2, 3)})
    b.set_yticks(range(len(rows_b)))
    b.set_yticklabels([r[0] for r in rows_b][::-1], fontsize=8)
    b.set_ylim(-0.7, len(rows_b) - 0.3)
    b.set_xlim(-4, 104)
    b.set_xticks([0, 20, 40, 60, 80, 100])
    b.set_xlabel("Drawings right in 100")
    b.set_title("It fails on the pictures it never practised")
    for ax, letter in ((a, "a"), (b, "b")):
        ax.text(-0.02, 1.08, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", ha="right", va="bottom")
    return fig


# ------------------------------------------------------------------------------------------------ figure 5
def _by_gap(ax, S, pick, color, label, dy=0.0, ls="-"):
    gaps = ["1-2", "3-5", "6-10", "11+"]
    xs = range(len(gaps))
    per = {s: [pick(S[s])[g] for g in gaps] for s in (1, 2, 3)}
    mean = [sum(per[s][i] for s in (1, 2, 3)) / 3 for i in xs]
    for s in (1, 2, 3):
        ax.plot(xs, per[s], color=color, lw=0.6, alpha=0.5, marker=SEED_MARK[s], ms=3.0, mfc="white", mew=0.7, ls=ls)
    ax.plot(xs, mean, color=color, lw=1.5, ls=ls)
    ax.text(3.12, mean[-1] + dy, label, color=color, fontsize=8, ha="left", va="center")


def fig_distance(d):
    S = d["seeds"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDE, 2.9), layout="constrained")
    fig.get_layout_engine().set(wspace=0.06)
    _by_gap(a, S, lambda r: r["fresh"]["gap"], BLUE, "sessions of\n6 to 20 turns", dy=3.0)
    _by_gap(a, S, lambda r: r["long"]["gap"], ORANGE, "sessions of\n30 to 48 turns", dy=-3.0, ls=(0, (4, 2)))
    _by_gap(a, S, lambda r: r["fresh_wiped"]["gap"], GREY, "links wiped at\nevery line end", dy=5.0, ls=(0, (1, 1.5)))
    _by_gap(b, S, lambda r: r["fresh"]["draw"]["gap"], BLUE, "sessions of\n6 to 20 turns", dy=-13.0)
    _by_gap(b, S, lambda r: r["long"]["draw"]["gap"], ORANGE, "sessions of\n30 to 48 turns", dy=11.0, ls=(0, (4, 2)))
    for ax in (a, b):
        ax.set_xticks(range(4))
        ax.set_xticklabels(["1 to 2", "3 to 5", "6 to 10", "11 or more"])
        ax.set_xlim(-0.25, 4.5)
        ax.set_ylim(-3, 101)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_xlabel("Turns since the thing was told or changed")
    a.set_ylabel("Replies right in 100")
    a.set_title("Recall fades with distance")
    b.set_title("So does drawing from memory")
    for ax, letter in ((a, "a"), (b, "b")):
        ax.text(-0.13, 1.08, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", ha="right", va="bottom")
    return fig


# ------------------------------------------------------------------------------------------------ figure 6
def fig_what_remembers(d):
    A = d["arms"]
    rows = [("CF", "Cascade with links that remember", True), ("CFH", "Links and memory cells", False),
            ("CH", "Memory cells", False), ("GRU", "GRU of the same size", False), ("C", "Cascade alone", False),
            ("C long", "Stretches four times as long", False), ("CM", "A plain network inside", False),
            ("CT", "A small transformer inside", False), ("CA", "Attention from circuit parts inside", False),
            ("CF wiped", "Links that remember, wiped at line ends", False)]
    fig, ax = plt.subplots(figsize=(WIDE, 3.3), layout="constrained")
    n = len(rows)
    for i, (k, lab, focal) in enumerate(rows):
        y = n - 1 - i
        col = ORANGE if focal else GREY
        vals = A[k]
        mean = sum(vals.values()) / 3
        ax.plot([mean, mean], [y - 0.32, y + 0.32], color=col, lw=2.0, solid_capstyle="butt", zorder=2)
        for q, s in enumerate((1, 2, 3)):
            ax.plot([vals[s]], [y + (q - 1) * 0.16], marker=SEED_MARK[s], ms=4.6, ls="none", mfc=col, mec=col, alpha=0.9,
                    zorder=3)
        ax.text(max(vals.values()) + 2.0, y, f"{mean:.0f}", ha="left", va="center", fontsize=8, color=DARK if focal else GREY)
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[1] for r in rows][::-1], fontsize=8)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlim(-3, 100)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Questions about things told, right in 100")
    ax.set_title("At one million numbers, only the links that remember lift recall")
    key = [Line2D([], [], color=GREY, lw=2.0, label="mean of three seeds"),
           Line2D([], [], marker="o", ms=4.6, ls="none", color=GREY, label="seed 1"),
           Line2D([], [], marker="s", ms=4.6, ls="none", color=GREY, label="seed 2"),
           Line2D([], [], marker="^", ms=4.6, ls="none", color=GREY, label="seed 3")]
    ax.legend(handles=key, loc="lower right", handlelength=1.2, borderaxespad=0.2)
    return fig


FIGURES = [("v1_fig1_architecture.png", fig_architecture), ("v1_fig2_time_constants.png", fig_time_constants),
           ("v1_fig3_training.png", fig_training), ("v1_fig4_bar.png", fig_bar), ("v1_fig5_distance.png", fig_distance),
           ("v1_fig6_what_remembers.png", fig_what_remembers)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="the folder to write the six PNG files to")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    style()
    d = load()
    for name, f in FIGURES:
        fig = f(d)
        fig.savefig(out / name)
        plt.close(fig)
        print("wrote", name, flush=True)


if __name__ == "__main__":
    main()
