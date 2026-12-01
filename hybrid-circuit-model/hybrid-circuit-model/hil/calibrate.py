"""Calibrate the bridge (M4): sweep each DAC and record what the ADC reads.

Run it twice, both times with the jack breakout and the two ADC wires in
place: first with no LEDs on the lines (checks the DAC levels and the ADC's
scale), then with the LEDs (measures each LED's current-voltage curve).
Results go to runs/calibration_<label>.json.

    python -m hil.calibrate --port COM5 --label open
    python -m hil.calibrate --port COM5 --label loaded
    python -m hil.calibrate --label sim-led --sim-load led     # no hardware
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hil import protocol as P  # noqa: E402
from hil.board_sim import R_OUT, SimBoard, SimLink  # noqa: E402


def sweep(link, cap=12, steps_per_level=50):
    rows = []
    seq = 0
    link.send(P.config_frame(cap=cap))
    for code in np.arange(0.0, cap + 0.01, 0.5):
        v_oc = code * P.V_PER_CODE
        readings = []
        for k in range(steps_per_level):
            reply = P.parse_reply(link.exchange(P.step_frame(seq, v_oc, v_oc)))
            seq += 1
            if k >= steps_per_level // 2:          # skip the settling half
                readings.append((reply["adc_left"], reply["adc_right"]))
        mean = np.mean(readings, axis=0)
        v_jack = [P.adc_to_volts(m) for m in mean]
        rows.append(dict(code=float(code), v_oc=float(v_oc),
                         adc_left=float(mean[0]), adc_right=float(mean[1]),
                         v_jack_left=v_jack[0], v_jack_right=v_jack[1],
                         mA_left=(v_oc - v_jack[0]) / R_OUT * 1000,
                         mA_right=(v_oc - v_jack[1]) / R_OUT * 1000))
    link.send(P.step_frame(seq, 0.0, 0.0))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="")
    ap.add_argument("--label", default="open")
    ap.add_argument("--sim-load", default="resistor", choices=["resistor", "led", "led+resistor", "open"])
    args = ap.parse_args()
    if args.port:
        from hil.link import SerialLink
        link = SerialLink(args.port)
    else:
        board = SimBoard(load="resistor", r=1e9 if args.sim_load == "open" else 220.0) \
            if args.sim_load in ("open", "resistor") else SimBoard(load=args.sim_load)
        link = SimLink(board)
    rows = sweep(link)
    link.close()
    print(f"{'code':>5s} {'V_dac':>6s} {'V_jack L':>9s} {'V_jack R':>9s} {'mA L':>7s} {'mA R':>7s}")
    for r in rows:
        print(f"{r['code']:5.1f} {r['v_oc']:6.3f} {r['v_jack_left']:9.3f} {r['v_jack_right']:9.3f} "
              f"{r['mA_left']:7.2f} {r['mA_right']:7.2f}")
    out = ROOT / "runs" / f"calibration_{args.label}.json"
    out.write_text(json.dumps(rows, indent=2))
    print("saved", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
