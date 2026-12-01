"""Play the wave circuit (W1) on the real lines in real time, steered from the keyboard.

    python -m hil.play                     # finds the board; type commands as it runs
    python -m hil.play --auto              # adds a random command every 0.7 s
    python -m hil.play --sim --auto --seconds 5      # dry run without the board

Commands are the usual two bits: type 0 then 1 for command 01, and so on.
    00  line 1 dimmer (shorter pulses)      01  line 1 brighter (longer pulses)
    10  line 2 slower                       11  line 2 faster
Shortcuts: q / a = line 1 brighter / dimmer, w / s = line 2 faster / slower.
x or Esc stops (Ctrl+C too); the lines are switched off on the way out.

The circuit steps every millisecond in step with the clock, and its two line
voltages go straight to the audio jack (3.3 V per model unit, capped at
2.64 V by the board). It runs with the line loads it was trained with, its own
model of them: the real LEDs' current is not measured or fed back, so no J2
wires are needed. That is open loop; hil/wave_tie.py is the real tie.

A summary goes to logs/play.txt.
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hil import protocol as P  # noqa: E402
from hil.loads import CAP_VOLTS, V_UNIT  # noqa: E402
from model.circuit import Circuit  # noqa: E402
from model.update import exact_step  # noqa: E402
from model.wave import build_wave_topology  # noqa: E402
from tasks.streams import COMMANDS, PULSE, pulse_shape  # noqa: E402
from tasks.waves import WaveConfig, initial_states  # noqa: E402

CFG = WaveConfig()
DT = 0.001
MIN_GAP = 0.30        # seconds between command onsets; each pulse lasts 0.1 s
MAX_QUEUE = 3         # commands typed faster than that wait, up to this many
SHORTCUTS = {"q": "01", "a": "00", "w": "11", "s": "10"}
WORDS = {"00": "line 1 dimmer", "01": "line 1 brighter", "10": "line 2 slower", "11": "line 2 faster"}


class Keys:
    """Key presses without waiting: msvcrt on Windows, typed lines (Enter) elsewhere."""

    def __init__(self):
        try:
            import msvcrt
            self.msvcrt = msvcrt
        except ImportError:
            import select
            self.msvcrt, self.select = None, select
        self.digits = ""

    def _raw(self):
        if self.msvcrt is not None:
            out = ""
            while self.msvcrt.kbhit():
                ch = self.msvcrt.getwch()
                if ch in ("\x00", "\xe0"):      # arrow or function key: drop its second code
                    self.msvcrt.getwch()
                    continue
                out += ch
            return out
        ready, _, _ = self.select.select([sys.stdin], [], [], 0)
        return sys.stdin.readline() if ready else ""

    def poll(self):
        """(new commands, stop?)"""
        cmds, stop = [], False
        for ch in self._raw().lower():
            if ch in ("x", "\x1b", "\x03"):
                stop = True
            elif ch in SHORTCUTS:
                cmds.append(SHORTCUTS[ch])
                self.digits = ""
            elif ch in "01":
                self.digits += ch
                if len(self.digits) == 2:
                    cmds.append(self.digits)
                    self.digits = ""
        return cmds, stop


class Auto:
    """A random command every `every` seconds, balanced so the memories stay inside their trained ranges.

    One command moves line 1's memory about 0.12 and line 2's about 0.06, so line 1
    may go one step either side of the middle and line 2 three.
    """

    def __init__(self, rng, every=0.7, limit=(1, 3)):
        self.rng, self.every, self.limit = rng, every, limit
        self.net = [0, 0]
        self.next_t = 1.0

    def poll(self, t):
        if t < self.next_t:
            return []
        self.next_t += self.every
        line = int(self.rng.integers(2))
        way = 1 if self.rng.random() < 0.5 else -1
        if abs(self.net[line] + way) > self.limit[line]:
            way = -way
        self.net[line] += way
        return [f"{line}{1 if way > 0 else 0}"]


def stream_value(t, active):
    """The two input streams at time t, from the command pulses still running."""
    u = np.zeros((1, 2))
    for onset, line, way in active:
        sh = float(pulse_shape(np.array([t - onset]))[0])
        u[0, 0] += sh * line
        u[0, 1] += sh * way
    return u


def play(link, p, seconds=0.0, auto=None, keys=None, seed=0, out=print, trace=None, realtime=True,
         memories=(0.625, 0.50)):
    """Runs the circuit, sending its line voltages to `link` every millisecond.

    trace: a list that receives each step's two jack voltages (volts).
    realtime=False steps as fast as it can on a virtual clock (for simulated runs).
    memories: the starting levels of the two memory nodes (M1 sets line 1's duty, M2 line 2's rate).
    auto: anything with poll(now) -> list of commands; play stops when it sets auto.finished.
    """
    topo = build_wave_topology()
    circ = Circuit(topo)
    r = topo.roles
    outs, mem = [r["OUT1"], r["OUT2"]], [r["M1"], r["M2"]]
    rng = np.random.default_rng(seed)
    v = initial_states(circ, 1, rng)
    v[0, mem[0]], v[0, mem[1]] = memories             # default: the middle of the trained ranges
    quiet = np.zeros((1, 2))
    for _ in range(int(round(CFG.warm / DT))):          # let the waves settle before the lines come on
        v = exact_step(circ, p, v, quiet, DT)

    link.send(P.config_frame(cap=12))
    queue, active, sent = deque(), [], []
    last_onset = -1e9
    bright = float(np.clip(v[0, outs[0]] * V_UNIT, 0, CAP_VOLTS))
    ups = deque()                                       # times line 2 crossed upward
    prev2 = v[0, outs[1]]
    frames, skipped, worst_lag, rx_bytes = 0, 0, 0.0, 0
    last_rx, warned, last_status = 0.0, False, -1.0
    s = 0
    t0 = time.perf_counter()
    try:
        while True:
            now = time.perf_counter() - t0 if realtime else s * DT + 0.5 * DT
            if seconds and now >= seconds:
                break
            if auto is not None and getattr(auto, "finished", False):
                break
            new, stop = keys.poll() if keys else ([], False)
            if stop:
                break
            if auto:
                new += auto.poll(now)
            for c in new:
                if len(queue) < MAX_QUEUE:
                    queue.append(c)

            target = int(now / DT) + 1
            worst_lag = max(worst_lag, (target - 1 - s) * DT)
            if target - s > 100:                         # more than 0.1 s behind (window dragged?): skip
                skipped += target - 1 - s
                s = target - 1
            while s < target:
                t = s * DT
                if queue and t >= last_onset + MIN_GAP:
                    c = queue.popleft()
                    line, way = COMMANDS[c]
                    active.append((t, line, way))
                    last_onset = t
                    sent.append((round(t, 3), c))
                active = [e for e in active if t - e[0] < PULSE]
                v = exact_step(circ, p, v, stream_value(t + 0.5 * DT, active), DT)
                s += 1
                x1 = float(np.clip(v[0, outs[0]] * V_UNIT, 0, CAP_VOLTS))
                if trace is not None:
                    trace.append((x1, float(np.clip(v[0, outs[1]] * V_UNIT, 0, CAP_VOLTS))))
                bright += DT / 0.3 * (x1 - bright)
                x2 = v[0, outs[1]]
                if prev2 < CFG.theta2 <= x2:
                    ups.append(s * DT)
                prev2 = x2
            while ups and ups[0] < s * DT - 1.5:
                ups.popleft()

            v_cmd = np.clip(v[0, outs] * V_UNIT, 0.0, CAP_VOLTS)
            link.send(P.step_frame(frames, v_cmd[0], v_cmd[1]))
            frames += 1
            if frames % 50 == 0:
                got = link.drain()
                rx_bytes += got
                if got:
                    last_rx = now
                elif now - last_rx > 2.0 and not warned:
                    out("\nThe board isn't answering. Was `run prog` done since it was plugged in?")
                    warned = True

            if now - last_status >= 0.25:
                last_status = now
                rate = (len(ups) - 1) / (ups[-1] - ups[0]) if len(ups) > 2 else 0.0
                last = f"{sent[-1][1]} {WORDS[sent[-1][1]]}" if sent else "no command yet"
                out(f"\r{now:7.1f} s | {last:<19s} | line 1 avg {bright:4.2f} V | line 2 {rate:4.1f} Hz"
                    f" | memories {v[0, mem[0]]:.2f} {v[0, mem[1]]:.2f}  ", end="", flush=True)

            if not realtime:
                continue
            next_t = s * DT                               # wait for the next millisecond
            wait = next_t - (time.perf_counter() - t0)
            if wait > 0.002:
                time.sleep(wait - 0.0015)
            while time.perf_counter() - t0 < next_t:
                pass
    except KeyboardInterrupt:
        pass
    finally:
        link.send(P.step_frame(frames, 0.0, 0.0))        # lines off (the watchdog would do it in 50 ms anyway)
        rx_bytes += link.drain()
    elapsed = time.perf_counter() - t0
    out("")
    return dict(seconds=round(elapsed, 2), frames=frames, frames_per_s=round(frames / max(elapsed, 1e-9)),
                steps=s, skipped_steps=skipped, worst_lag_ms=round(worst_lag * 1000, 1),
                reply_bytes=rx_bytes, replies_expected=frames, commands=sent)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="runs/w1_final.npz")
    ap.add_argument("--port", default="auto")
    ap.add_argument("--sim", action="store_true", help="the simulated board instead of the real one")
    ap.add_argument("--auto", action="store_true", help="add a random command every 0.7 s")
    ap.add_argument("--seconds", type=float, default=0.0, help="stop after this long (0: when you press x)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    f = np.load(ROOT / args.run)
    if "kind" not in f.files or str(f["kind"]) != "wave":
        sys.exit(f"{args.run} is not a wave circuit; use runs/w1_final.npz")
    p = {k: f[k].copy() for k in ("w", "a", "b", "c", "k")}
    if args.sim:
        from hil.board_sim import SimBoard, SimLink
        link, where = SimLink(SimBoard(load="led")), "the simulated board"
    else:
        from hil.link import SerialLink
        link = SerialLink(args.port)
        where = link.port
    print(f"Playing {args.run} on {where}. Line 1's pulses get longer or shorter, line 2's rate faster or slower.")
    print("Type a command: 00 line 1 dimmer, 01 brighter, 10 line 2 slower, 11 faster")
    print("(or q/a for line 1, w/s for line 2). x or Esc stops.")
    rng = np.random.default_rng(args.seed)
    rep = play(link, p, seconds=args.seconds, auto=Auto(rng) if args.auto else None, keys=Keys(), seed=args.seed)
    link.close()
    lines = [f"played {args.run} on {where} for {rep['seconds']} s",
             f"frames sent: {rep['frames']} ({rep['frames_per_s']} a second; the circuit stepped {rep['steps']} ms)",
             f"worst lag behind the clock: {rep['worst_lag_ms']} ms; steps skipped: {rep['skipped_steps']}",
             f"reply bytes from the board: {rep['reply_bytes']} (8 per frame when every reply arrives)",
             "commands (seconds, command): " + (", ".join(f"{t} {c}" for t, c in rep["commands"]) or "none")]
    print("\n".join(lines))
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs" / "play.txt").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
