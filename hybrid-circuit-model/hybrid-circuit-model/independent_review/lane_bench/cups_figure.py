"""Redraws results/cups_game/cups_game_by_circuit.png from the result digests (15 December 2026).

Every cups-game run of CS1, CS2, CS2b, CS2c, CS2d, CS2e, CS2f, CS2g and CS2i: the share of beats with the ball's place
right on beats 129-256 of the test, one mark a seed. Nothing is averaged and nothing is left out. A run that repeats
an earlier one with the same score is drawn once. Plain matplotlib; the numbers are read from the digests beside this
file and from nowhere else.

usage (from lane_bench/):  python -I -B cups_figure.py [--out results/cups_game/cups_game_by_circuit.png]
"""
import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
TWO = re.compile(r"^\d+\.\d\d$")
OURS = [("L", "Layered circuit with no loop"), ("LF", "Loop circuit as built (16 loop cells)"),
        ("LS", "… with two-switch links"), ("LA", "… with its own answer fed back"),
        ("LW", "Wide loop (64 loop cells)"), ("LP", "One looped layer (144 cells)"),
        ("LFv", "Loop circuit, lively start"), ("LWv", "Wide loop, lively start"),
        ("LPv", "One looped layer, lively start"), ("F1", "Input cells, looped layer, output cells"),
        ("K1", "… with its gates held fixed"), ("K2", "… with strongly signed starting links"),
        ("K12", "… with both"), ("T1", "… gates as ChatGPT's, links left free"),
        ("T2", "… links tied, sharpness left untrained"), ("K3", "… links tied as ChatGPT's are (six seeds)"),
        ("KXr", "… the same, then more practice from rest"),
        ("KXc", "… the same, then practice in a continuing stream")]
MARK = {2000: ("o", 4.3, True, "2,000 practice updates"), 6000: ("^", 4.8, False, "6,000 practice updates"),
        8000: ("D", 3.9, False, "6,000, then 2,000 more at a low rate")}
THEIRS = [("D0", "Looped layer as ChatGPT built it"), ("D1", "… with soft signals"), ("D4", "… with every cell fast"),
          ("D2", "… with no input layer (lanes straight in)"), ("D3", "… with cells reading the answer"),
          ("D5", "… no input layer, cell readout, fast cells"),
          ("E1", "Cells only: input cells, looped layer, output cells")]
GROUPS = [("Our cell (layered.py)", OURS, "#1B6CA8"), ("ChatGPT's cell, rebuilt", THEIRS, "#B8500F"),
          ("Reference, not a circuit", [("G", "GRU")], "#6B6B6B")]


def far_rows(name, arm_col, seed_col, upd_col=None, task_col=None, upd=2000):
    """(arm, seed, updates, share right on beats 129-256) for every cups run in one digest."""
    p = HERE / "results" / name / "digest.txt"
    out = []
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        t = line.split()
        if len(t) < 8 or not t[seed_col].isdigit():
            continue
        if task_col is not None and t[task_col] != "SHELL":
            continue
        if task_col is None and not re.match(r"^[A-Z][A-Za-z]?\d{1,2}$", t[arm_col]):
            continue
        run = [i for i in range(len(t) - 3) if all(TWO.match(x) for x in t[i:i + 4])]
        if run:                                              # the four band scores; the last is beats 129-256
            out.append((t[arm_col], int(t[seed_col]), int(t[upd_col]) if upd_col is not None else upd,
                        float(t[run[0] + 3])))
    return out


def kx_rows(name="circuit_state2i"):
    """CS2i's second table: (stage, seed, share right on beats 129-256) for 'before', 'carry' and 'rest'."""
    p = HERE / "results" / name / "digest.txt"
    out = []
    if p.exists():
        for line in p.read_text().splitlines():
            t = line.split()
            if len(t) >= 6 and t[0].isdigit() and t[1] in ("before", "carry", "rest"):
                out.append((t[1], int(t[0]), float(t[5])))
    return out


def read_all():
    rows = (far_rows("circuit_state", 1, 2, 3, 0) + far_rows("circuit_state2", 1, 2, 3, 0)
            + far_rows("circuit_state2b", 1, 2, None, 0) + far_rows("circuit_state2c", 1, 2, None, 0)
            + far_rows("circuit_state2d", 0, 1) + far_rows("circuit_state2e", 0, 1, 2)
            + far_rows("circuit_state2f", 0, 1, 2) + far_rows("circuit_state2g", 0, 1, upd=6000)
            + far_rows("circuit_state2i", 1, 2, 3, 0))
    data = {}
    for arm, seed, upd, far in rows:
        arm = "LPv" if arm == "F0" else arm                  # CS2f's F0 is LPv with 6,000 updates
        data.setdefault((arm, upd), {})[seed] = far
    for stage, seed, far in kx_rows():
        if stage == "before":                                # K3 itself; seeds 1-3 repeat CS2g's runs to the digit
            k3 = data.setdefault(("K3", 6000), {})
            assert seed not in k3 or abs(k3[seed] - far) < 0.005
            k3[seed] = far
        else:
            data.setdefault(("KXc" if stage == "carry" else "KXr", 8000), {})[seed] = far
    return data


def draw(data, out):
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.frameon": False,
                         "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400,
                         "savefig.bbox": "tight"})
    n_rows = sum(len(g[1]) for g in GROUPS) + len(GROUPS)
    fig, ax = plt.subplots(figsize=(7.2, 0.27 * n_rows + 1.0))
    y, yt, yl, heads = 0.0, [], [], []
    for title, arms, col in GROUPS:
        heads.append((y, title))
        y += 1.0
        for arm, label in arms:
            ups = [u for u in MARK if (arm, u) in data]
            for u in ups:
                off = 0.0 if len(ups) == 1 else (-0.17 if u == 2000 else 0.17)
                marker, ms, filled, _ = MARK[u]
                seeds = sorted(data[(arm, u)])
                step = 0.085 if len(seeds) <= 3 else 0.06    # one mark a seed, spread a little so none hides another
                for i, s in enumerate(seeds):
                    ax.plot(data[(arm, u)][s], y + off + (i - (len(seeds) - 1) / 2.0) * step, marker=marker, ms=ms,
                            mfc=col if filled else "white", mec=col, mew=1.0, ls="none", zorder=3, clip_on=False)
            if not ups:
                ax.text(66.0, y, "no result yet", ha="center", va="center", color="#6B6B6B", fontsize=7,
                        style="italic")
            yt.append(y)
            yl.append(label)
            y += 1.0
    ax.axvline(100.0 / 3.0, color="#6B6B6B", lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.axvline(90.0, color="#6B6B6B", lw=0.8, ls=(0, (1, 2)), zorder=1)
    ax.set_ylim(y - 0.4, -0.75)
    ax.set_xlim(27.0, 102.5)
    ax.set_xticks([100.0 / 3.0, 50, 75, 90, 100])
    ax.set_xticklabels(["33\n(chance)", "50", "75", "90\n(pass mark)", "100"])
    ax.set_yticks(yt)
    ax.set_yticklabels(yl)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    for yy, title in heads:
        ax.text(-0.005, yy, title, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=9,
                fontweight="bold")
    ax.set_xlabel("Beats with the ball's place right, beats 129-256 of the test (%)")
    ax.legend(handles=[Line2D([], [], marker=m, ls="none", mfc="#444444" if filled else "white", mec="#444444", ms=ms,
                              label=label) for m, ms, filled, label in MARK.values()],
              loc="lower center", bbox_to_anchor=(0.36, 1.0), ncol=3, handletextpad=0.3, columnspacing=1.2,
              borderaxespad=0.2)
    ax.set_title("Cups game: each mark is one seed of one circuit", loc="left", pad=22)
    fig.subplots_adjust(left=0.47, right=0.975, top=0.90, bottom=0.11)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "results" / "cups_game" / "cups_game_by_circuit.png"))
    a = ap.parse_args()
    data = read_all()
    for k in sorted(data):
        print(k, [data[k][s] for s in sorted(data[k])])
    print("marks:", sum(len(v) for v in data.values()))
    draw(data, Path(a.out))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
