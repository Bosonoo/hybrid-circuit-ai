"""M2: train the circuit on the four commands (L1, backprop through time).

Usage:
    python train_commands.py --iters 600 --out runs/m2_all.npz
    python train_commands.py --holdout 10 --out runs/m2_holdout_10.npz   # transfer test
    python train_commands.py --init runs/m2_final.npz --load sim-led --out runs/m5_led_sim.npz
    python train_commands.py --init runs/m2_final.npz --load cal:runs/calibration_loaded.json --out runs/m5_led_real.npz
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from learn.backprop import train  # noqa: E402
from learn.eprop import EProp  # noqa: E402
from model.circuit import Circuit, build_topology, designed_params, init_params  # noqa: E402
from tasks.commands import TaskConfig, build_batch, loss_and_grad  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wiring", type=int, default=0)
    ap.add_argument("--holdout", default="", help="a command never shown in training, e.g. 10")
    ap.add_argument("--init", default="", help="continue from a saved run")
    ap.add_argument("--out", default="runs/m2_all.npz")
    ap.add_argument("--designed", action="store_true", help="start from the designer's sketch")
    ap.add_argument("--learner", default="backprop", choices=["backprop", "eprop-local", "eprop-random"])
    ap.add_argument("--ramp-start", type=int, default=150)
    ap.add_argument("--ramp-len", type=int, default=250)
    ap.add_argument("--slope-weight", type=float, default=0.2, help="weight of the 10 s drift penalty")
    ap.add_argument("--hold-weight", type=float, default=0.5, help="final weight of the short-term holding penalty")
    ap.add_argument("--margin", type=float, default=0.05, help="training margin, as a fraction of the range")
    ap.add_argument("--band", default="", help="BASE,RANGE in model volts, e.g. 0.5,0.25 for the band where "
                    "red LEDs conduct (default: 0,0.6)")
    ap.add_argument("--load", default="", help="train with the real line loads: sim-led, sim-led+resistor, "
                    "sim-resistor, or cal:<calibration json>")
    args = ap.parse_args()

    allowed = tuple(c for c in ("00", "01", "10", "11") if c != args.holdout)
    cfg = TaskConfig(allowed=allowed, margin=args.margin)
    if args.band:
        cfg.base, cfg.R = (float(x) for x in args.band.split(","))
    topo = build_topology(seed=args.wiring)
    load = None
    if args.load:
        from hil.loads import LineLoads, tied_topology
        topo = tied_topology(topo)
        load = LineLoads.from_spec(args.load).bind(topo)
    circ = Circuit(topo)
    if args.init:
        saved = np.load(args.init)
        p = {k: saved[k].copy() for k in ("w", "a", "b", "c", "k")}
    elif args.designed:
        p = designed_params(topo, args.wiring)
    else:
        p = init_params(topo, args.wiring)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    log_path = out.with_suffix(".log")
    log_file = open(log_path, "w")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    log(f"wiring {args.wiring}: {topo.describe()}; commands trained: {', '.join(allowed)}")
    if load is not None:
        log(f"line loads: {load.describe()}")

    def schedule(it):
        """Curriculum: learn to respond first, then to respond cleanly and hold."""
        f = min(1.0, max(0.0, (it - args.ramp_start) / args.ramp_len))
        f2 = min(1.0, max(0.0, (it - args.ramp_start - args.ramp_len) / args.ramp_len))
        return dict(dir=3.0, cap=0.3, ind=0.5 * f, hold=0.05 + (args.hold_weight - 0.05) * f, range=0.3, slope=args.slope_weight * f2)

    t0 = time.time()
    grad_fn = None
    if args.learner.startswith("eprop"):
        grad_fn = EProp(circ, variant=args.learner.split("-")[1], seed=args.seed).grads
    log(f"learner: {args.learner}")
    hist = train(circ, p, cfg, loss_and_grad, build_batch, iters=args.iters, batch=args.batch,
                 lr=args.lr, seed=args.seed, log=log, schedule=schedule, grad_fn=grad_fn, load=load)
    np.savez(out, wiring=args.wiring, holdout=args.holdout, load=args.load, base=cfg.base, R=cfg.R, **p)
    meta = dict(args=vars(args), seconds=round(time.time() - t0, 1), final=hist[-1])
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=float))
    log(f"saved {out.relative_to(ROOT)} after {meta['seconds']}s")


if __name__ == "__main__":
    main()
