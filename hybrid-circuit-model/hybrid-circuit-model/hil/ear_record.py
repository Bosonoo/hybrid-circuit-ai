"""Recordings for the ear test (HANDOFF build step 3): W1 holds many levels on the real lines while LINE IN records.

    python hil\\ear_record.py --session s1 --seed 1          # about 4 minutes on the board
    python hil\\ear_record.py --session sim1 --sim           # simulated board and line-in, no hardware

As in `run listen`: W1 plays on the board's jack in real time and the PC's blue LINE IN records both lines at
48 kHz. Instead of one command a second, each level is held for HOLD seconds and then moved by a burst of one or
two random commands, kept within the circuit's trained range (line 1 within 2 steps of rest, line 2 within 4).
Saved to runs\\ear\\<session>\\: audio.npy (int16, 48 kHz, left = line 1, right = line 2), trace.npy (the circuit's
own jack volts, 1 kHz), commands.json, and info.json with listen.py's alignment (where circuit time t sits in the
recording). lfm3\\ear_test.py turns these into windows, labels and the encoder's features.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hil.listen import LineIn, analyze, simulate_line_in  # noqa: E402
from hil.play import play  # noqa: E402

HOLD = 4.0
LIMITS = (2, 4)            # commands either way from rest: line 1, line 2


class HoldWalk:
    """Every HOLD seconds, one or two random commands, each line kept within LIMITS of where it started."""

    def __init__(self, rng, start=2.0):
        self.rng, self.next_t, self.net = rng, start, [0, 0]

    def poll(self, t):
        if t < self.next_t:
            return []
        self.next_t += HOLD
        out = []
        for _ in range(int(self.rng.integers(1, 3))):
            line = int(self.rng.integers(2))
            way = 1 if self.rng.random() < 0.5 else -1
            if abs(self.net[line] + way) > LIMITS[line]:
                way = -way
            self.net[line] += way
            out.append(f"{line}{1 if way > 0 else 0}")
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True)
    ap.add_argument("--seconds", type=float, default=240.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--run", default="runs/w1_final.npz")
    ap.add_argument("--port", default="auto")
    args = ap.parse_args()
    f = np.load(ROOT / args.run)
    p = {k: f[k].copy() for k in ("w", "a", "b", "c", "k")}
    out = ROOT / "runs" / "ear" / args.session
    out.mkdir(parents=True, exist_ok=True)
    trace, rec = [], None
    if args.sim:
        from hil.board_sim import SimBoard, SimLink
        link, where = SimLink(SimBoard(load="resistor")), "simulated board"
    else:
        from hil import protocol as P
        from hil.link import SerialLink
        rec = LineIn("line")
        link = SerialLink(args.port)
        where = link.port
        ok = 0
        for k in range(5):
            try:
                P.parse_reply(link.exchange(P.step_frame(250 + k, 0.0, 0.0)))
                ok += 1
            except (TimeoutError, ValueError):
                link.resync()
        if not ok:
            link.close()
            print(f"The board on {where} isn't answering: run prog, then try again.")
            return 2
        rec.start()
        time.sleep(0.5)
    print(f"Recording session {args.session} on {where}: {args.seconds:.0f} s, a new level every {HOLD:.0f} s...")
    run = play(link, p, seconds=args.seconds, auto=HoldWalk(np.random.default_rng(args.seed)), keys=None,
               trace=trace, realtime=not args.sim, out=lambda *a, **k: None, seed=args.seed)
    link.close()
    if args.sim:
        audio, fs, device, gaps = simulate_line_in(trace, seed=args.seed), 48000, "simulated line-in", 0
    else:
        time.sleep(0.5)
        audio, fs, device, gaps = rec.stop(), rec.fs, rec.name, rec.overflows
    rep, ex = analyze(trace, run["commands"], audio, fs)
    np.save(out / "audio.npy", np.clip(np.round(audio * 32767), -32768, 32767).astype(np.int16))
    np.save(out / "trace.npy", np.asarray(trace, dtype=np.float32))
    (out / "commands.json").write_text(json.dumps(run["commands"]))
    info = dict(session=args.session, seed=args.seed, board=str(where), device=device, fs=fs, recording_gaps=gaps,
                seconds=args.seconds, hold_s=HOLD, limits=LIMITS, frames_per_s=run["frames_per_s"],
                worst_lag_ms=run["worst_lag_ms"], commands=len(run["commands"]),
                offset_s=rep["lines_reach_the_recording_ms_after_the_circuit"] / 1000.0,
                input_inverts=rep["input_inverts"], line_in_time_constant_ms=rep["line_in_time_constant_ms"],
                edges_found_pct=rep["circuit_edges_found_on_the_real_line_pct"],
                peak_level_pct=rep["peak_level_pct"], edge_correlation=rep["edge_correlation"])
    (out / "info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
