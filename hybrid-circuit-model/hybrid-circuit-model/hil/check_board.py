"""First contact with the real board (M4): is the bridge design answering?

    python -m hil.check_board              # finds the board's COM port itself
    python -m hil.check_board --port COM5
    python -m hil.check_board --sim        # against the simulated board

Sends 500 step frames with both lines held at 0 V and checks every reply
(header, checksum, sequence number) and the round-trip time. Then it goes
quiet for 2 s, so the watchdog switches the lines off (LED D1 lights), and
checks the board answers again. Nothing needs to be plugged into the jack.
The summary also goes to logs/check_board.json.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hil import protocol as P  # noqa: E402


def frames(link, n, start):
    ok, lost, bad, rtts, adc = 0, 0, 0, [], []
    for k in range(n):
        s = start + k
        t0 = time.perf_counter()
        try:
            reply = P.parse_reply(link.exchange(P.step_frame(s, 0.0, 0.0)))
        except TimeoutError:
            lost += 1
            link.resync()
            continue
        except ValueError:
            bad += 1
            link.resync()
            continue
        rtts.append((time.perf_counter() - t0) * 1000.0)
        if reply["seq"] != (s & 0xFF):
            bad += 1
            link.resync()
            continue
        ok += 1
        adc.append((reply["adc_left"], reply["adc_right"]))
    return ok, lost, bad, rtts, adc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="auto")
    ap.add_argument("--sim", action="store_true", help="use the simulated board")
    args = ap.parse_args()
    if args.sim:
        from hil.board_sim import SimBoard, SimLink
        link, where = SimLink(SimBoard(load="resistor")), "simulated board"
    else:
        from hil.link import SerialLink
        link = SerialLink(args.port)
        where = link.port
    print(f"Board on {where}. Sending 500 frames with both lines at 0 V...")
    link.send(P.config_frame(cap=12))
    time.sleep(0.05)
    link.resync()
    ok, lost, bad, rtts, adc = frames(link, 500, 0)
    med = statistics.median(rtts) if rtts else float("nan")
    p95 = sorted(rtts)[int(0.95 * (len(rtts) - 1))] if rtts else float("nan")
    print(f"  answered {ok} of 500 frames; {lost} lost, {bad} garbled or out of order")
    print(f"  round trip: median {med:.2f} ms, 95th percentile {p95:.2f} ms")
    if adc:
        mean_l = sum(a for a, _ in adc) / len(adc)
        mean_r = sum(b for _, b in adc) / len(adc)
        print(f"  ADC inputs 0 and 1: {P.adc_to_volts(mean_l):.3f} V and {P.adc_to_volts(mean_r):.3f} V "
              "(meaningless until the J2 wires are in)")
    print("Going quiet for 2 s: LED D1 should light up now (lines switched off)...")
    time.sleep(2.0)
    link.resync()
    ok2, lost2, bad2, _, _ = frames(link, 50, 500)
    print(f"  after the pause it answered {ok2} of 50 frames")
    link.close()

    link_ok = ok >= 495 and ok2 >= 48
    print()
    print(f"  {'PASS' if link_ok else 'FAIL'}  the board answers frames, and again after the watchdog")
    if rtts and med > 5.0:
        print("  NOTE  round trips are slow: set the COM port's latency timer to 1 ms "
              "(Device Manager > Ports > USB Serial Port > Port Settings > Advanced)")
    if not link_ok:
        print("  If it answered nothing: was `run prog` done since the board was last plugged in?")
    out = dict(port=str(where), answered=ok, lost=lost, garbled=bad, round_trip_ms_median=med,
               round_trip_ms_p95=p95, answered_after_pause=ok2, adc_mean_codes=[mean_l, mean_r] if adc else None,
               passed=link_ok)
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs" / "check_board.json").write_text(json.dumps(out, indent=2))
    return 0 if link_ok else 1


if __name__ == "__main__":
    sys.exit(main())
