"""Figure: the wave circuit answering commands (W1), on the exact update.

Left: what the commands do over time (line 1's brightness, line 2's pulse rate).
Right: close-ups of each line's raw voltage (120 ms for line 1, 500 ms for
line 2), before its first command and after its second.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model.circuit import Circuit  # noqa: E402
from model.update import simulate  # noqa: E402
from model.wave import build_wave_topology, crossings  # noqa: E402
from tasks.streams import make_events, stream_fn  # noqa: E402
from tasks.waves import initial_states  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
INK, QUIET, GRID = "#191919", "#666666", "#e6e6e6"
V_UNIT = 3.3
CMDS = ["01", "01", "11", "11", "00", "00", "10", "10"]
LABEL = {"00": "dimmer", "01": "brighter", "10": "slower", "11": "faster"}
WARM, SPACING = 1.4, 0.7
ONSETS = [WARM + SPACING * k for k in range(len(CMDS))]
END = ONSETS[-1] + 1.2


def main(run="runs/w1_waves.npz"):
    topo = build_wave_topology()
    circ = Circuit(topo)
    s = np.load(ROOT / run)
    p = {k: s[k] for k in ("w", "a", "b", "c", "k")}
    v0 = initial_states(circ, 1, np.random.default_rng(11))
    v0[0, topo.roles["M1"]] = 0.55
    v0[0, topo.roles["M2"]] = 0.45
    dt = 0.001
    t, traj = simulate(circ, p, v0, stream_fn(make_events([CMDS], [ONSETS])), END, dt)
    L = circ.levels(traj)[0] * V_UNIT
    # brightness: line 1's average voltage over each pulse cycle; rate: from line 2's cycles
    up1 = crossings(L[:, 0], 0.32 * V_UNIT, dt)
    idx = np.round(up1 / dt).astype(int)
    bright = np.array([L[i:j, 0].mean() for i, j in zip(idx[:-1], idx[1:])])
    bright_t = 0.5 * (up1[1:] + up1[:-1])
    ups = crossings(L[:, 1], 0.28 * V_UNIT, dt)
    rate_t, rate = 0.5 * (ups[1:] + ups[:-1]), 1.0 / np.diff(ups)

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": QUIET, "axes.labelcolor": INK,
                         "xtick.color": QUIET, "ytick.color": QUIET})
    fig = plt.figure(figsize=(12, 6.4))
    gs = fig.add_gridspec(2, 3, width_ratios=[3.2, 1, 1], hspace=0.5, wspace=0.28)
    show = t >= 0.8
    for row, (y, ty, color, ylabel) in enumerate([(bright, bright_t, BLUE, "Line 1 average voltage (V)"),
                                                  (rate, rate_t, ORANGE, "Line 2 pulse rate (Hz)")]):
        ax = fig.add_subplot(gs[row, 0])
        m = ty >= 0.8
        ax.plot(ty[m], y[m], color=color, lw=2, solid_capstyle="round")
        for c, on in zip(CMDS, ONSETS):
            ax.axvspan(on, on + 0.1, color="#f0f0f0", lw=0)
            if (row == 0) == (c[0] == "0"):
                ax.text(on + 0.05, 1.02, LABEL[c], transform=ax.get_xaxis_transform(), ha="center",
                        va="bottom", fontsize=8, color=INK)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_xlim(0.8, END)
        if row == 1:
            ax.set_xlabel("Time (s)")
        # close-ups: before the first command for this line, and after its second
        first = [on for c, on in zip(CMDS, ONSETS) if (c[0] == "0") == (row == 0)]
        span = 0.12 if row == 0 else 0.5
        for j, (t0, title) in enumerate([(first[0] - span - 0.05, "before"),
                                         (first[1] + 0.65 - span, "after two commands")]):
            ax2 = fig.add_subplot(gs[row, 1 + j])
            seg = (t >= t0) & (t < t0 + span)
            ax2.plot((t[seg] - t0) * 1000, L[seg, row], color=color, lw=1.6)
            ax2.set_ylim(-0.1, 2.4)
            ax2.set_title(title, fontsize=9.5, color=INK, loc="left")
            ax2.set_xlabel("ms")
            ax2.grid(axis="y", color=GRID, lw=0.8)
            for side in ("top", "right"):
                ax2.spines[side].set_visible(False)
            if j == 0:
                ax2.set_ylabel("Line voltage (V)")
    fig.suptitle("The circuit makes its own waves: commands widen or narrow line 1's pulses and speed up or "
                 "slow down line 2's", x=0.06, ha="left", fontsize=12.5, color=INK, fontweight="bold")
    out = ROOT / "reports" / "w1_waves.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
