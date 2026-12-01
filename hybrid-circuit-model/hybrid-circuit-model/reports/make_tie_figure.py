"""Figure: the trained circuit driving simulated real lines through the tie loop.

Top row: line voltages at the DAC. Bottom row: the current each line draws.
Columns: resistor lines; LED lines with the circuit trained on resistors;
LED lines after retraining with the LEDs in the loop, in the band where they light.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hil.board_sim import SimBoard, SimLink  # noqa: E402
from hil.loads import V_UNIT  # noqa: E402
from hil.tie import run_tie  # noqa: E402
from model.circuit import Circuit, build_topology  # noqa: E402
from tasks.commands import initial_states  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
INK, QUIET, GRID = "#191919", "#666666", "#e6e6e6"
CMDS = ["01", "11", "00", "10", "01", "11"]
LABEL = {"00": "L1 ↓", "01": "L1 ↑", "10": "L2 ↓", "11": "L2 ↑"}
ONSETS = [1.0 + 0.45 * k for k in range(len(CMDS))]
END = ONSETS[-1] + 2.0
SHOW_FROM = 0.7


def load_params(run):
    s = np.load(ROOT / run)
    return int(s["wiring"]), {k: s[k].copy() for k in ("w", "a", "b", "c", "k")}


def tie(run, board_load):
    wiring, p = load_params(run)
    topo = build_topology(wiring)
    v0 = initial_states(Circuit(topo), 1, np.random.default_rng(5))
    link = SimLink(SimBoard(load=board_load))
    levels, jack, amps = run_tie(topo, p, link, CMDS, ONSETS, END, v0)
    t = (np.arange(len(levels)) + 1) * 0.001
    return t, levels * V_UNIT, amps * 1000


def main():
    cols = [("Resistor lines (220 Ω)", "runs/m2_final.npz", "resistor"),
            ("Red LEDs, circuit trained on resistors", "runs/m2_final.npz", "led"),
            ("Red LEDs, retrained with LEDs in the loop", "runs/m5_led_band_d.npz", "led")]
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": QUIET, "axes.labelcolor": INK,
                         "xtick.color": QUIET, "ytick.color": QUIET})
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.4), sharex=True,
                             gridspec_kw=dict(height_ratios=[3, 2], hspace=0.12, wspace=0.18))
    for c, (title, run, board) in enumerate(cols):
        t, volts, ma = tie(run, board)
        m = t >= SHOW_FROM
        for r, (y, unit) in enumerate([(volts, "Line voltage at the DAC (V)"), (ma, "Line current (mA, log)")]):
            ax = axes[r, c]
            if r == 1:
                y = np.maximum(y, 0.01)                     # log axis: show "off" as 0.01 mA
            ax.plot(t[m], y[m, 0], color=BLUE, lw=2, label="Line 1", solid_capstyle="round")
            ax.plot(t[m], y[m, 1], color=ORANGE, lw=2, label="Line 2", solid_capstyle="round")
            ax.grid(axis="y", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for on in ONSETS:
                ax.axvspan(on, on + 0.1, color="#f0f0f0", lw=0)
            if c == 0:
                ax.set_ylabel(unit)
            if r == 0:
                ax.set_title(title, loc="left", fontsize=10.5, color=INK, pad=20)
                for cmd, on in zip(CMDS, ONSETS):
                    ax.text(on + 0.05, 1.01, LABEL[cmd], transform=ax.get_xaxis_transform(),
                            ha="center", va="bottom", fontsize=8.5, color=INK)
            else:
                ax.set_xlabel("Time (s)")
        axes[0, c].set_ylim(0.6, 2.8)
        axes[1, c].set_yscale("log")
        axes[1, c].set_ylim(0.01, 20)
        axes[1, c].set_yticks([0.01, 0.1, 1, 10])
        axes[1, c].set_yticklabels(["≤0.01", "0.1", "1", "10"])
    axes[0, 0].legend(loc="upper left", frameon=False, fontsize=9, ncol=2)
    for ax in axes[0, 1:]:
        ax.tick_params(axis="y", labelleft=True)
    fig.suptitle("Resistor lines behave as trained; LED lines need training with the LEDs in the loop",
                 x=0.06, ha="left", fontsize=12.5, color=INK, fontweight="bold")
    out = ROOT / "reports" / "m4_tie.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main()
