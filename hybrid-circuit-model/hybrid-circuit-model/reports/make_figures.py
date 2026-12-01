"""Figure: the circuit's response to commands, before and after training."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model.circuit import Circuit, build_topology, designed_params  # noqa: E402
from model.update import simulate  # noqa: E402
from tasks.commands import initial_states  # noqa: E402
from tasks.streams import make_events, stream_fn  # noqa: E402

R = 0.6
BLUE, ORANGE = "#257de0", "#f47230"
INK, QUIET, GRID = "#191919", "#666666", "#e6e6e6"
CMDS = ["01", "01", "11", "00", "10", "11", "01", "10"]
LABEL = {"00": "L1 ↓", "01": "L1 ↑", "10": "L2 ↓", "11": "L2 ↑"}
ONSETS = [0.5 + 0.45 * k for k in range(len(CMDS))]
HOLD_START, END = 4.1, 14.1


def run(circ, p):
    rng = np.random.default_rng(3)
    v0 = initial_states(circ, 1, rng)
    _, settle = simulate(circ, p, v0, lambda t: np.zeros((1, 2)), 5.0, 0.005)
    ev = make_events([CMDS], [ONSETS])
    t, traj = simulate(circ, p, settle[:, -1], stream_fn(ev), END, 0.001)
    return t, circ.levels(traj)[0] / R * 100


def main():
    topo = build_topology(0)
    circ = Circuit(topo)
    s = np.load(ROOT / "runs" / "m2_final.npz")
    trained = {k: s[k] for k in ("w", "a", "b", "c", "k")}
    rows = [("Before training (designed start)", designed_params(topo, 0)),
            ("After training", trained)]
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": QUIET, "axes.labelcolor": INK,
                         "xtick.color": QUIET, "ytick.color": QUIET})
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.2), sharey=True,
                             gridspec_kw=dict(width_ratios=[4.1, 3.0], wspace=0.04, hspace=0.45))
    for r, (name, p) in enumerate(rows):
        t, lv = run(circ, p)
        for c, (lo, hi) in enumerate([(0.0, HOLD_START), (HOLD_START, END)]):
            ax = axes[r, c]
            m = (t >= lo) & (t <= hi)
            ax.plot(t[m], lv[m, 0], color=BLUE, lw=2, label="Line 1", solid_capstyle="round")
            ax.plot(t[m], lv[m, 1], color=ORANGE, lw=2, label="Line 2", solid_capstyle="round")
            ax.set_xlim(lo, hi)
            ax.grid(axis="y", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if c == 0:
                ax.set_ylabel("Line level (% of range)")
                for cmd, on in zip(CMDS, ONSETS):
                    ax.axvspan(on, on + 0.1, color="#f0f0f0", lw=0)
                    ax.text(on + 0.05, 1.02, LABEL[cmd], transform=ax.get_xaxis_transform(),
                            ha="center", va="bottom", fontsize=9, color=INK)
                ax.set_title(f"{name}: eight commands", loc="left", fontsize=10.5,
                             color=INK, pad=18)
            else:
                ax.spines["left"].set_visible(False)
                ax.tick_params(axis="y", length=0)
                ax.set_title("then 10 s with no commands", loc="left", fontsize=10.5,
                             color=INK, pad=18)
                y1, y2 = lv[m, 0][-1], lv[m, 1][-1]
                gap = 6.0                                     # keep the two labels apart
                if abs(y1 - y2) < gap:
                    mid, sgn = 0.5 * (y1 + y2), (1 if y1 >= y2 else -1)
                    y1, y2 = mid + sgn * gap / 2, mid - sgn * gap / 2
                ax.text(hi, y1, "  Line 1", color=INK, va="center", fontsize=9)
                ax.text(hi, y2, "  Line 2", color=INK, va="center", fontsize=9)
            if r == 1:
                ax.set_xlabel("Time (s)")
    axes[0, 0].legend(loc="lower left", frameon=False, fontsize=9, ncol=2)
    fig.suptitle("After training, each command moves only its own line, and the level holds",
                 x=0.06, ha="left", fontsize=13, color=INK, fontweight="bold")
    out = ROOT / "reports" / "m2_response.png"
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main()
