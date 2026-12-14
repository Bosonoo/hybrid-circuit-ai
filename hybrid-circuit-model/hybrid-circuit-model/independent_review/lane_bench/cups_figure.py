"""The cups game in one picture: every arm of CS1, CS2, CS2b and CS2c, and ChatGPT's SX arms (15 December 2026).
Plain matplotlib; redraws results/cups_game/cups_game_by_arm.png from the digests alone.

usage (from lane_bench/):
  python -I -B cups_figure.py [--chatgpt-digest PATH] [--out PATH]
The ChatGPT digest is shared_board/chatgpt/round2/results/SX/digest.txt on branch chatgpt-v1; without it its two
rows are left out.
"""
import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OURS, THEIRS, GRU = "#1f5fa8", "#b3541e", "#555555"


def rows(path, far_col, need=None):
    """{(task, arm, updates or None, seed): (FAR, the whole row)} from one of this bench's digests."""
    out = {}
    if not path.exists():
        return out
    for ln in path.read_text().splitlines():
        p = ln.split()
        if len(p) > far_col and p[0] in ("LATEST", "TOGGLE", "COUNT3", "SHELL") and p[2].isdigit():
            upd = int(p[3]) if need == "updates" else None
            out[(p[0], p[1], upd, int(p[2]))] = (float(p[far_col]), p)
    return out


def gather(chatgpt_digest=None):
    cs1 = rows(RES / "circuit_state" / "digest.txt", 8, "updates")
    cs2 = rows(RES / "circuit_state2" / "digest.txt", 8, "updates")
    cs2b = rows(RES / "circuit_state2b" / "digest.txt", 8)
    cs2c = rows(RES / "circuit_state2c" / "digest.txt", 9)
    far = lambda d, arm, upd=None: [d[k][0] for k in sorted(d) if k[0] == "SHELL" and k[1] == arm and k[2] == upd]  # noqa: E731
    start = lambda arm: [float(cs2c[k][1][4]) for k in sorted(cs2c) if k[0] == "SHELL" and k[1] == arm]  # noqa: E731
    arms = [("A GRU of the same size", far(cs1, "G", 2000), GRU, None),
            ("The plain layered circuit (no loop)", far(cs1, "L", 2000), OURS, None),
            ("Loop of 16 cells", far(cs1, "LF", 2000), OURS, None),
            ("Loop of 16, three times the practice", far(cs2, "LF", 6000), OURS, None),
            ("Loop of 16 + two-switch links", far(cs2, "LS", 2000), OURS, None),
            ("Loop of 16 + two-switch links, three times the practice", far(cs2, "LS", 6000), OURS, None),
            ("Loop of 16 + its own last answer", far(cs2, "LA", 2000), OURS, None),
            ("Loop of 64 cells", far(cs2b, "LW"), OURS, None),
            ("One looped layer of 144 cells", far(cs2b, "LP"), OURS, None),
            ("Loop of 16, lively start", far(cs2c, "LFv"), OURS, start("LFv")),
            ("Loop of 64, lively start", far(cs2c, "LWv"), OURS, start("LWv")),
            ("One looped layer of 144, lively start", far(cs2c, "LPv"), OURS, start("LPv"))]
    if chatgpt_digest and Path(chatgpt_digest).exists():
        sx = {}
        for ln in Path(chatgpt_digest).read_text().splitlines():
            p = ln.split()
            if len(p) >= 7 and re.fullmatch(r"[GDS][123]", p[0]):
                sx.setdefault(p[0][0], []).append(float(p[6]))
        arms += [("ChatGPT's looped layer of 154 cells (its own cell)", sx.get("D", []), THEIRS, None),
                 ("ChatGPT's, with a series switch", sx.get("S", []), THEIRS, None)]
    return [a for a in arms if a[1]]


def draw(arms, out):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "savefig.dpi": 400})
    fig, ax = plt.subplots(figsize=(7.2, 0.33 * len(arms) + 1.1))
    for i, (name, vals, colour, _) in enumerate(arms):
        y = len(arms) - 1 - i
        offs = [0.16 * (j - (len(vals) - 1) / 2) for j in range(len(vals))]
        ax.scatter(vals, [y + o for o in offs], s=26, color=colour, zorder=3,
                   marker="s" if colour == THEIRS else "D" if colour == GRU else "o")
        won = sum(v >= 90.0 for v in vals)
        ax.text(104, y, f"{won} of {len(vals)}", va="center", ha="left", fontsize=8, color="#333333")
    ax.axvline(100 / 3, color="#999999", lw=0.8, ls=(0, (3, 3)), zorder=1)
    ax.axvline(90, color="#999999", lw=0.8, zorder=1)
    ax.text(100 / 3, len(arms) - 0.35, "chance", ha="center", va="bottom", fontsize=7, color="#6B6B6B")
    ax.text(90, len(arms) - 0.35, "pass line", ha="center", va="bottom", fontsize=7, color="#6B6B6B")
    ax.text(104, len(arms) - 0.35, "seeds that\nlearned it", ha="left", va="bottom", fontsize=7, color="#6B6B6B")
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels([a[0] for a in reversed(arms)], fontsize=8)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(25, 118)
    ax.set_xticks([40, 60, 80, 100])
    ax.set_ylim(-0.6, len(arms) + 0.2)
    ax.set_xlabel("Beats with the ball's cup right, beats 129-256 of 256 (%); one mark a seed")
    fig.suptitle("The cups game: which builds keep track of the ball", x=0.01, ha="left", fontsize=10)
    fig.subplots_adjust(left=0.47, right=0.99, top=0.9, bottom=0.12)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chatgpt-digest", default=None)
    ap.add_argument("--out", default=str(RES / "cups_game" / "cups_game_by_arm.png"))
    a = ap.parse_args()
    arms = gather(a.chatgpt_digest)
    draw(arms, Path(a.out))
    for name, vals, _, st in arms:
        print(f"{name:58s} {vals}" + (f"  starting loop strength {st}" if st else ""))
    print(f"wrote {a.out} from {len(arms)} arms")


if __name__ == "__main__":
    main()
