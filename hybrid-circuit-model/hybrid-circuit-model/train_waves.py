"""W1: train the wave circuit on the four commands (backprop through time, midpoint steps).

    00 / 01   line 1 dimmer / brighter by pulse width, at the same peak voltage
    10 / 11   line 2 slower / faster pulses

Usage:
    python train_waves.py --iters 600 --out runs/w1_waves.npz
    python train_waves.py --init runs/w1_waves.npz --iters 300 --lr 0.005 --out runs/w1_waves_ft.npz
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
from model.circuit import Circuit  # noqa: E402
from model.wave import build_wave_topology, designed_wave_params  # noqa: E402
from tasks.waves import WaveConfig, build_batch, loss_and_grad  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default="", help="continue from a saved run")
    ap.add_argument("--out", default="runs/w1_waves.npz")
    ap.add_argument("--ramp-start", type=int, default=60)
    ap.add_argument("--ramp-len", type=int, default=200)
    ap.add_argument("--ind", type=float, default=0.5, help="final weight of independence")
    ap.add_argument("--hold", type=float, default=0.5, help="final weight of holding")
    ap.add_argument("--slope", type=float, default=0.0, help="final weight of the 10 s drift penalty, "
                    "phased in after the holding ramp")
    args = ap.parse_args()

    cfg = WaveConfig()
    topo = build_wave_topology()
    circ = Circuit(topo)
    if args.init:
        saved = np.load(ROOT / args.init)
        p = {k: saved[k].copy() for k in ("w", "a", "b", "c", "k")}
    else:
        p = designed_wave_params(topo)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(out.with_suffix(".log"), "w")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    log(f"wave circuit: {topo.describe()}; start: {args.init or 'designed'}")

    def schedule(it):
        f = min(1.0, max(0.0, (it - args.ramp_start) / max(1, args.ramp_len)))
        f2 = min(1.0, max(0.0, (it - args.ramp_start - args.ramp_len) / max(1, args.ramp_len)))
        return dict(dir=3.0, cap=0.3, range=0.3, shape=1.0,
                    ind=0.05 + (args.ind - 0.05) * f, hold=0.05 + (args.hold - 0.05) * f,
                    peak=0.05 + 0.25 * f, slope=args.slope * f2)

    t0 = time.time()
    hist = train(circ, p, cfg, loss_and_grad, build_batch, iters=args.iters, batch=args.batch,
                 lr=args.lr, seed=args.seed, log=log, schedule=schedule, method="midpoint", log_every=10)
    np.savez(out, kind="wave", **p)
    meta = dict(args=vars(args), seconds=round(time.time() - t0, 1), final=hist[-1])
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=float))
    log(f"saved {out.relative_to(ROOT)} after {meta['seconds']}s")


if __name__ == "__main__":
    main()
