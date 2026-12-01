"""The tie loop (M4/M5): the model's output nodes drive real lines, and the
real lines' measured currents flow back into the model every step.

Each step:
  1. the model takes one exact step, with each output node's load current set
     to the current last measured on its real line;
  2. each output node's voltage becomes its DAC's raw (open-circuit) voltage;
  3. the board drives the lines and returns the jack voltages it measured;
  4. each line's real current is (raw voltage - jack voltage) / 75 ohms.

The DAC's 75-ohm output resistance is part of the real circuit, so nothing
corrects for it. Units: model voltage 1.0 = 3.3 V; model conductance 1.0 is
chosen so the model's own line load (0.5) equals a 75 + 220 ohm path.

    python -m hil.tie                                   # simulated board, resistor loads
    python -m hil.tie --load led                        # simulated board, bare red LEDs
    python -m hil.tie --run runs/m5_led_sim.npz --load led
    python -m hil.tie --port COM5 --open-cal runs/calibration_open.json     # the real board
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

from hil import protocol as P  # noqa: E402
from hil.board_sim import R_OUT, SimBoard, SimLink  # noqa: E402
from hil.loads import CAP_VOLTS, I_UNIT, V_UNIT, LineLoads, tied_topology  # noqa: E402
from model.circuit import Circuit, build_topology  # noqa: E402
from model.update import exact_step, simulate  # noqa: E402
from tasks.commands import initial_states  # noqa: E402
from tasks.streams import COMMANDS, make_events, stream_fn  # noqa: E402


class TiedCircuit(Circuit):
    """The model's circuit with its two line loads replaced by currents set from outside."""

    def __init__(self, topo):
        super().__init__(tied_topology(topo))
        self.extra = None

    def injected(self, p, u):
        I = super().injected(p, u)
        return I if self.extra is None else I + self.extra


class DacCorrection:
    """Commanded DAC voltage -> the open-circuit voltage it really gives, from an open-jack sweep."""

    def __init__(self, path=""):
        self.table = None
        if path:
            rows = json.loads(Path(path).read_text())
            self.table = (np.array([r["v_oc"] for r in rows]),
                          np.array([r["v_jack_left"] for r in rows]),
                          np.array([r["v_jack_right"] for r in rows]))

    def __call__(self, v_cmd):
        if self.table is None:
            return v_cmd
        x, left, right = self.table
        return np.array([np.interp(v_cmd[0], x, left), np.interp(v_cmd[1], x, right)])


def run_tie(topo, p, link, cmds, onsets, duration, v0, dt=0.001, dac=None):
    circ = TiedCircuit(topo)
    r = topo.roles
    outs = [r["OUT1"], r["OUT2"]]
    u_fn = stream_fn(make_events([cmds], [onsets]))
    dac = dac or DacCorrection()
    steps = int(round(duration / dt))
    v = v0.copy()
    i_meas = np.zeros(2)
    levels = np.zeros((steps, 2))
    jack = np.zeros((steps, 2))
    amps = np.zeros((steps, 2))
    link.send(P.config_frame(cap=12))
    # Prime the lines at the starting levels; the reply describes an older window, so it is dropped.
    v_cmd = np.clip(v[0, outs] * V_UNIT, 0.0, CAP_VOLTS)
    link.exchange(P.step_frame(255, v_cmd[0], v_cmd[1]))
    v_oc_prev = dac(v_cmd)
    lost = 0
    v_jack = np.zeros(2)
    for s in range(steps):
        extra = np.zeros((1, topo.n))
        extra[0, outs] = -i_meas / I_UNIT
        circ.extra = extra
        v = exact_step(circ, p, v, u_fn(s * dt + 0.5 * dt), dt)
        v_cmd = np.clip(v[0, outs] * V_UNIT, 0.0, CAP_VOLTS)
        reply = exchange_step(link, s, v_cmd)
        if reply is None:                               # lost or garbled: keep the last current
            lost += 1
            if lost > max(20, steps // 100):
                raise RuntimeError(f"{lost} replies lost in {s + 1} steps; check the cable and the port")
        else:
            v_jack = np.array([P.adc_to_volts(reply["adc_left"]), P.adc_to_volts(reply["adc_right"])])
            i_meas = (v_oc_prev - v_jack) / R_OUT      # the window that just ended ran at v_oc_prev
        v_oc_prev = dac(v_cmd)
        levels[s] = v[0, outs]
        jack[s] = v_jack
        amps[s] = i_meas
    return levels, jack, amps


def exchange_step(link, s, v_cmd):
    """One step frame and its reply; None if the reply was lost, garbled, stale or from a tripped watchdog."""
    try:
        reply = P.parse_reply(link.exchange(P.step_frame(s, v_cmd[0], v_cmd[1])))
    except (TimeoutError, ValueError):
        link.resync()
        return None
    if reply["seq"] != (s & 0xFF) or reply["lines_off"]:
        link.resync()
        return None
    return reply


def run_model_only(topo, p, cmds, onsets, duration, v0, dt=0.001, load=None):
    """The model on its own: with its trained fixed loads, or with an ideal copy of the line loads."""
    events = stream_fn(make_events([cmds], [onsets]))
    if load is None:
        circ = Circuit(topo)
        _, traj = simulate(circ, p, v0, events, duration, dt)
        return circ.levels(traj)[0, 1:]
    circ = TiedCircuit(topo)
    load.bind(circ.topo)
    steps = int(round(duration / dt))
    v = v0.copy()
    levels = np.zeros((steps, 2))
    for s in range(steps):
        extra = np.zeros((1, topo.n))
        extra[0, load.outs] = -load.current(v[:, load.outs])[0]
        circ.extra = extra
        v = exact_step(circ, p, v, events(s * dt + 0.5 * dt), dt)
        levels[s] = v[0, load.outs]
    return levels


def score(levels, cmds, onsets, dt=0.001, R=0.6):
    """Per command: did its line move the right way by 2% of range, and the other stay within 1%?"""
    rows = []
    for c, t in zip(cmds, onsets):
        line = 0 if COMMANDS[c][0] < 0 else 1
        way = COMMANDS[c][1]
        pre = levels[int((t - 0.03) / dt): int(t / dt)].mean(0)
        post = levels[int((t + 0.27) / dt): int((t + 0.30) / dt)].mean(0)
        d = post - pre
        rows.append(dict(moved=bool(way * d[line] >= 0.02 * R), other_ok=bool(abs(d[1 - line]) <= 0.01 * R),
                         move=float(way * d[line] / R), other=float(abs(d[1 - line]) / R)))
    return rows


def evaluate(run, board_load="resistor", ohms=220.0, port="", sequences=6, open_cal="", seed=99, keep=False,
             hold_s=0.0):
    """Random 6-command sequences through the tie loop; with hold_s > 0, then that long with no commands."""
    s = np.load(ROOT / run)
    topo = build_topology(int(s["wiring"]))
    p = {k: s[k].copy() for k in ("w", "a", "b", "c", "k")}
    trained_load = str(s["load"]) if "load" in s.files else ""
    R = float(s["R"]) if "R" in s.files else 0.6
    ref_load = LineLoads.from_spec(trained_load) if trained_load else None
    if port:
        from hil.link import SerialLink
        link = SerialLink(port)
        where = f"board on {port}"
    else:
        link = SimLink(SimBoard(load=board_load, r=ohms))
        where = f"simulated board, {board_load} load"
    rng = np.random.default_rng(seed)
    rows_tie, rows_model, gaps, traces, drifts = [], [], [], [], []
    t0 = time.time()
    for k in range(sequences):
        cmds = [str(rng.choice(list(COMMANDS))) for _ in range(6)]
        onsets = list(0.6 + 0.35 * np.arange(6))
        dur = onsets[-1] + 0.5 + hold_s
        v0 = initial_states(Circuit(topo), 1, rng)
        lv_tie, jack, amps = run_tie(topo, p, link, cmds, onsets, dur, v0, dac=DacCorrection(open_cal))
        lv_model = run_model_only(topo, p, cmds, onsets, dur, v0, load=ref_load)
        rows_tie += score(lv_tie, cmds, onsets, R=R)
        rows_model += score(lv_model, cmds, onsets, R=R)
        gaps.append(float(np.abs(lv_tie[600:] - lv_model[600:]).max() / R * 100))
        if hold_s > 0:
            h0 = int(round((onsets[-1] + 0.6) / 0.001))
            seg = lv_tie[h0:h0 + int(round(10.0 / 0.001))]
            drifts += list(np.abs(seg - seg[0]).max(0) / R * 100 * (10.0 / max(0.001 * len(seg), 1e-9)))
        if keep:
            traces.append(dict(cmds=cmds, onsets=onsets, tie=lv_tie, model=lv_model, jack=jack, amps=amps))
    link.close()
    rep = dict(
        run=run, where=where, trained_with=trained_load or "fixed 0.5 loads (a 220 ohm resistor)",
        commands=len(rows_tie),
        tie_direction=float(np.mean([r["moved"] for r in rows_tie])),
        tie_independence=float(np.mean([r["other_ok"] for r in rows_tie])),
        tie_median_move_pct=float(np.median([r["move"] for r in rows_tie]) * 100),
        tie_p95_other_pct=float(np.percentile([r["other"] for r in rows_tie], 95) * 100),
        model_direction=float(np.mean([r["moved"] for r in rows_model])),
        model_independence=float(np.mean([r["other_ok"] for r in rows_model])),
        max_gap_tie_vs_model_pct_of_range=float(max(gaps)),
        hold_drift_per_10s_pct=dict(max=float(max(drifts)), median=float(np.median(drifts))) if drifts else None,
        line_current_range_mA=[float(np.concatenate([t["amps"] for t in traces]).min() * 1000) if keep else None,
                               float(np.concatenate([t["amps"] for t in traces]).max() * 1000) if keep else None],
        seconds=round(time.time() - t0, 1),
    )
    return rep, traces


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/m2_final.npz")
    ap.add_argument("--load", default="resistor", choices=["resistor", "led", "led+resistor"],
                    help="what the simulated board has on its lines")
    ap.add_argument("--ohms", type=float, default=220.0)
    ap.add_argument("--port", default="", help="serial port of the real board, e.g. COM5")
    ap.add_argument("--open-cal", default="", help="open-jack calibration, to correct the DAC levels")
    ap.add_argument("--sequences", type=int, default=6)
    ap.add_argument("--hold", type=float, default=0.0, help="seconds of quiet after each sequence, to measure drift")
    args = ap.parse_args()
    rep, _ = evaluate(args.run, args.load, args.ohms, args.port, args.sequences, args.open_cal, keep=True,
                      hold_s=args.hold)
    print(json.dumps(rep, indent=1))
    tag = "board" if args.port else args.load.replace("+", "_")
    name = Path(args.run).stem
    (ROOT / "runs" / f"m4_tie_{name}_{tag}.json").write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
