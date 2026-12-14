"""Scorecard: every tested skill against the pass line written before its test.

Draws shared_board/claude/capability_scorecard_15_dec.png from the two agents' committed result files.
It reads numbers and draws them; it trains nothing and scores nothing.

  python -I -B capability_scorecard.py --chatgpt-results <folder holding ChatGPT's cg_* result folders>

Claude's digests are read from lane_bench/results/ on branch claude-v1-hand (the default below). ChatGPT's
per-seed files (cg_native_facts, cg_hold_revision, cg_stream_check, cg_native_sleep) are on branch chatgpt-v1
under the same results/ folder; pass that folder if this checkout does not hold them.

Each dot is one training seed. A row counts as met only when all three seeds reach its pass line. Rows come from
different networks and test sets, so read each row against its own line, not against other rows.

Written 15 December 2026 by Claude (an AI assistant made by Anthropic).
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "hybrid-circuit-model" / "hybrid-circuit-model" / "independent_review" / "lane_bench" / "results"
SEEDS = (1, 2, 3)
MET, NOT, GREY = "#1F5FA8", "#C45A00", "#6B6B6B"


def rows_of(path, skip=4):
    return [ln.split() for ln in Path(path).read_text().split("\n")[skip:] if ln.strip()]


def load(claude, chatgpt):
    """Returns the rows to draw: (label, values for seeds 1-3 or None, values before the added fields or None,
    pass line or None)."""
    c2d = {(p[0], p[1], int(p[2]), p[3]): (float(p[4]), float(p[6]), float(p[7]))
           for p in rows_of(claude / "circuit_lean" / "digest.txt") if len(p) >= 9}
    arm_rows = lambda name: [p for p in rows_of(claude / name / "digest.txt")
                             if len(p) > 12 and p[0] in ("G", "L0", "LB") and p[1] in ("1", "2", "3")]
    ch2 = {(p[0], int(p[1])): float(p[9]) for p in arm_rows("hand_trace_toy")}    # started and finished %
    ch3 = {(p[0], int(p[1])): float(p[10]) for p in arm_rows("hand_wish_toy")}    # started and made %
    # C3's networks trained on pixels, once its digest holds them: rows "pix LB <seed> ..."
    c3 = None
    c3_file = claude / "trace_lean" / "digest.txt"
    if c3_file.exists():
        pix = {int(p[2]): float(p[8]) for p in rows_of(c3_file) if len(p) > 8 and p[0] == "pix" and p[1] == "LB"
               and p[2] in ("1", "2", "3")}
        if len(pix) == 3:
            c3 = [pix[s] for s in SEEDS]

    js = lambda *parts: json.loads(chatgpt.joinpath(*parts).read_text())
    before = {s: js("cg_native_facts", f"M_s{s}.json")["fresh"]["facts"] for s in SEEDS}
    r1 = {s: js("cg_hold_revision", f"M_s{s}.json") for s in SEEDS}
    talk = {s: js("cg_stream_check", "r1", f"M_s{s}.json") for s in SEEDS}
    talk0 = {s: js("cg_stream_check", "fresh", f"M_s{s}.json") for s in SEEDS}
    sleep = {s: js("cg_native_sleep", f"M_s{s}.json")["summary"] for s in SEEDS}
    fact = lambda k: ([r1[s]["facts"][k] for s in SEEDS], [before[s][k] for s in SEEDS])
    return [
        ("hdr", "Eye and hand (Claude's tests)"),
        ("Reach a new target, from pixels", [c2d[("PIXF", "LBH", s, "E50")][0] for s in SEEDS], None, 90),
        ("Stay still when nothing is asked", [c2d[("PIXF", "LBH", s, "E50")][2] for s in SEEDS], None, 90),
        ("Trace a shown stroke, clean signals", [ch2[("LB", s)] for s in SEEDS], None, 90),
        ("Trace a shown stroke, from pixels", c3, None, 90),
        ("Draw a named shape, nothing shown", [ch3[("LB", s)] for s in SEEDS], None, 80),
        ("hdr", "Words and memory (ChatGPT's tests)"),
        ("Use a fact it was just told", *fact("FT1_held_d0"), 85),
        ("Use it after two other turns", *fact("FT1_held_d2"), 85),
        ("Use a correction", *fact("FT2_newest"), 90),
        ("Keep a second fact unchanged", *fact("FT3_kept"), 90),
        ("Say it does not know", *fact("FT4_dont_know"), 80),
        ("Answer a question worded a new way", [r1[s]["wording"]["sixth_value"] for s in SEEDS], None, None),
        ("Long conversation, all eight answers right", [talk[s]["session"]["all_eight"] for s in SEEDS],
         [talk0[s]["session"]["all_eight"] for s in SEEDS], 50),
        ("Follow-up question in ordinary talk", [talk[s]["conversation"]["T1"] for s in SEEDS], None, 50),
        ("Recall after a restart (no added fields)", [sleep[s]["SL1"] for s in SEEDS], None, 80),
    ]


def draw(rows, out):
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out",
        "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
    })
    fig, ax = plt.subplots(figsize=(7.2, 4.9))
    fig.subplots_adjust(left=0.36, right=0.985, top=0.915, bottom=0.215)
    ax.spines["left"].set_visible(False)
    off = (-0.2, 0.0, 0.2)
    labels, places, n_met, n_judged, y = [], [], 0, 0, 0.0
    for r in rows:
        if r[0] == "hdr":
            y += 0.55 if y else 0.0
            ax.text(-3, y, r[1], ha="left", va="center", fontsize=9)
            y += 1.0
            continue
        label, vals, before, line = r
        labels.append(label)
        places.append(y)
        ax.axhline(y, color="#E4E4E4", lw=0.5, zorder=0)
        if line is not None:
            ax.plot([line, line], [y - 0.36, y + 0.36], color="black", lw=1.3, solid_capstyle="butt", zorder=3)
        if before is not None:
            ax.plot(before, [y + o for o in off], ls="none", marker="o", ms=4.2, mfc="white", mec=GREY, mew=0.9,
                    zorder=4)
        if vals is None:
            ax.text(45, y, "trained runs still going", ha="center", va="center", color=GREY, fontsize=8)
            verdict = "no result yet"
        elif line is None:
            ax.plot(vals, [y + o for o in off], ls="none", marker="D", ms=4.0, mfc=GREY, mec=GREY, zorder=5)
            verdict = "no pass line"
        else:
            met = all(v >= line for v in vals)
            n_judged += 1
            n_met += met
            ax.plot(vals, [y + o for o in off], ls="none", marker="o" if met else "s", ms=4.6,
                    mfc=MET if met else NOT, mec="white", mew=0.4, zorder=5)
            verdict = "met" if met else "not met"
        shown = "-" if vals is None else ", ".join(f"{v:.2f}" for v in vals)
        was = "" if before is None else "   before the added fields: " + ", ".join(f"{v:.2f}" for v in before)
        print(f"{label:44s} line {str(line):>4s}   {shown:22s} {verdict}{was}")
        y += 1.0
    ax.set_yticks(places)
    ax.set_yticklabels(labels)
    ax.set_ylim(y - 0.4, -0.6)
    ax.set_xlim(-3, 103)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("Test cases passed (%)")
    ax.tick_params(axis="y", length=0)
    fig.text(0.012, 0.985, f"Separate circuits clear {n_met} of {n_judged} written pass lines; no test yet joins them",
             ha="left", va="top", fontsize=9)
    handles = [Line2D([], [], ls="none", marker="o", ms=4.6, mfc=MET, mec="white", mew=0.4),
               Line2D([], [], ls="none", marker="s", ms=4.6, mfc=NOT, mec="white", mew=0.4),
               Line2D([], [], ls="none", marker="|", ms=9, mec="black", mew=1.3),
               Line2D([], [], ls="none", marker="o", ms=4.2, mfc="white", mec=GREY, mew=0.9),
               Line2D([], [], ls="none", marker="D", ms=4.0, mfc=GREY, mec=GREY)]
    fig.legend(handles, ["met on all three training runs", "not met", "pass line, written before the test",
                         "same circuit before the added memory fields", "no pass line was set"],
               loc="lower left", bbox_to_anchor=(0.012, 0.0), ncol=2, columnspacing=2.0, handletextpad=0.5)
    fig.savefig(out)
    plt.close(fig)
    print(f"met {n_met} of {n_judged} pass lines; wrote {Path(out).name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--claude-results", type=Path, default=RESULTS,
                    help="folder holding circuit_lean/, hand_trace_toy/, hand_wish_toy/ (and trace_lean/)")
    ap.add_argument("--chatgpt-results", type=Path, default=RESULTS,
                    help="folder holding cg_native_facts/, cg_hold_revision/, cg_stream_check/, cg_native_sleep/")
    ap.add_argument("--out", type=Path, default=HERE / "capability_scorecard_15_dec.png")
    a = ap.parse_args()
    draw(load(a.claude_results, a.chatgpt_results), a.out)
