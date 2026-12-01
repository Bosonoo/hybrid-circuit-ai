"""The wave circuit (W1) driving lines through the tie loop, with a simulated board.

Line 1's brightness is scored as the average current its LED (or resistor)
actually draws; line 2's rate from its voltage crossings. Each command is
compared with the window before it, as in the W1 tests.

    python -m hil.wave_tie --run runs/w1_waves.npz --load led
    python -m hil.wave_tie --run runs/w1_waves.npz --port COM5        # the real board
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hil.board_sim import SimBoard, SimLink  # noqa: E402
from hil.tie import run_tie  # noqa: E402
from model.circuit import Circuit  # noqa: E402
from model.wave import build_wave_topology  # noqa: E402
from tasks.streams import COMMANDS  # noqa: E402
from tasks.waves import WaveConfig, brightness, initial_states, log_rate  # noqa: E402

CFG = WaveConfig()


def evaluate(run, board_load="led", port="", sequences=8, seed=5):
    topo = build_wave_topology()
    s = np.load(ROOT / run)
    p = {k: s[k].copy() for k in ("w", "a", "b", "c", "k")}
    if port:
        from hil.link import SerialLink
        link = SerialLink(port)
    else:
        link = SimLink(SimBoard(load=board_load))
    rng = np.random.default_rng(seed)
    n = int(round(CFG.win / CFG.dt))
    rows, currents = [], []
    for _ in range(sequences):
        cmds = [str(rng.choice(list(COMMANDS))) for _ in range(6)]
        onsets = [CFG.warm + CFG.spacing * j for j in range(6)]
        v0 = initial_states(Circuit(topo), 1, rng)
        levels, _, amps = run_tie(topo, p, link, cmds, onsets, onsets[-1] + CFG.spacing + 0.01, v0)
        ma = amps * 1000.0
        currents.append(ma)

        def feats(t0):
            i = int(round(t0 / CFG.dt))
            bright, _ = brightness(ma[None, i:i + n, 0])
            lf, ok, _ = log_rate(levels[None, i:i + n, 1], CFG.theta2, CFG.dt)
            return float(bright[0]), float(lf[0]), bool(ok[0])

        for c, t in zip(cmds, onsets):
            b0, f0, ok0 = feats(t - CFG.win)
            b1, f1, ok1 = feats(t + CFG.settle)
            line, way = (0 if COMMANDS[c][0] < 0 else 1), COMMANDS[c][1]
            rows.append(dict(line=line, way=way, b_rel=(b1 - b0) / max(b0, 1e-6), rate_rel=float(np.exp(f1 - f0) - 1)
                             if ok0 and ok1 else np.nan, b0=b0))
    link.close()
    l1 = [r for r in rows if r["line"] == 0 and r["b0"] > 0.05]
    l2 = [r for r in rows if r["line"] == 1 and not np.isnan(r["rate_rel"])]
    allma = np.concatenate(currents)
    rep = dict(
        run=run, lines=board_load if not port else f"board on {port}",
        line1_commands=len(l1),
        line1_right_way=float(np.mean([r["way"] * r["b_rel"] > 0 for r in l1])),
        line1_median_brightness_change_pct=float(np.median([r["way"] * r["b_rel"] for r in l1]) * 100),
        line1_other_line_rate_change_p95_pct=float(np.nanpercentile([abs(r["rate_rel"]) for r in l1], 95) * 100),
        line2_commands=len(l2),
        line2_right_way=float(np.mean([r["way"] * r["rate_rel"] > 0 for r in l2])),
        line2_median_rate_change_pct=float(np.median([r["way"] * r["rate_rel"] for r in l2]) * 100),
        line2_other_line_brightness_change_p95_pct=float(np.percentile([abs(r["b_rel"]) for r in l2], 95) * 100),
        line_current_peak_mA=[float(np.percentile(allma[:, 0], 99)), float(np.percentile(allma[:, 1], 99))],
    )
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/w1_waves.npz")
    ap.add_argument("--load", default="led", choices=["resistor", "led", "led+resistor"])
    ap.add_argument("--port", default="")
    ap.add_argument("--sequences", type=int, default=8)
    args = ap.parse_args()
    rep = evaluate(args.run, args.load, args.port, args.sequences)
    print(json.dumps(rep, indent=1))
    tag = "board" if args.port else args.load.replace("+", "_")
    (ROOT / "runs" / f"{Path(args.run).stem}_tie_{tag}.json").write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
