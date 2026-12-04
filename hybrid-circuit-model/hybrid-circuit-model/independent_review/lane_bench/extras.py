"""Follow-up checks added AFTER seeing seed 1 of the first set. They are not part of the pass marks:
each is a change suggested by a seed-1 result, tried on seed 1 and then repeated on other seeds.

usage: python -I -B -u extras.py <job> [--seed 1] [--device cuda|cpu] [--updates N]
jobs:
  x1_long_typing        E1's circuit with four times the practice (6,000 updates)
  x2_level_ladder       E2's single level lane, read inside the circuit by 8 input points with stepped
                        thresholds (a comparator ladder) instead of one input point
  x3_soft_pixels        E6 with gently sloped input gates on the pixel lanes, so brightness passes through
                        as a level instead of being cut to on/off
  x3_long_pointer       E6's circuit with four times the practice
  x4_typing | x4_lanes_labelled | x4_pointer
                        E1, E2 (one lane per symbol) and E6 unchanged except for --lr-scale: the champion's
                        learning rates were set for much bigger batches of text, and seed 1 bounced up and down
"""
import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import lane_bench as lb  # noqa: E402


class LadderTask(lb.CopyTask):
    """One lane carrying a level. Inside the circuit the lane feeds K input points whose gates open at
    K stepped levels, so a level arrives as 'how many gates are open'."""

    def __init__(self, K, lens, dev, **kw):
        super().__init__(K, lens, dev, enc="level", **kw)
        self.sym_lanes = K
        self.n_in = K + 1

    def encode(self, sym, in_word, port_on, general_on):
        return super().encode(sym, in_word, port_on, general_on).expand(-1, -1, -1, self.K)

    def setup(self, net):
        K, N = self.K, net.N
        thr = (torch.arange(K, device=self.dev, dtype=torch.float64) + 0.5) / K
        gain = 4.0 * K
        with torch.no_grad():
            net.gc.a[:K] = gain
            net.gc.b[:K] = -gain * thr
            net.gc.a[N:N + K] = -gain
            net.gc.b[N:N + K] = gain * thr


def soft_input_gates(net, n):
    """Input gates with a gentle slope around the middle of the range: the gate opening follows the level."""
    N = net.N
    with torch.no_grad():
        net.gc.a[:n] = 4.0
        net.gc.b[:n] = -2.0
        net.gc.a[N:N + n] = -4.0
        net.gc.b[N:N + n] = 2.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=0)
    ap.add_argument("--hid", type=int, default=256)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--lr-scale", type=float, default=1.0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = a.device

    def say(msg):
        print(msg, flush=True)

    setup = None
    if a.job == "x1_long_typing":
        task, updates = lb.CopyTask(16, range(1, 7), dev, mark_len=4, extra_lens=(8, 10)), 6000
    elif a.job == "x2_level_ladder":
        task, updates = LadderTask(8, range(1, 5), dev, S=8, mark_len=3), 1500
        setup = task.setup
    elif a.job == "x3_soft_pixels":
        task, updates = lb.PointerTask(False, dev), 1500
        setup = lambda net: soft_input_gates(net, task.n_in)  # noqa: E731
    elif a.job == "x3_long_pointer":
        task, updates = lb.PointerTask(False, dev), 6000
    elif a.job == "x4_typing":
        task, updates = lb.CopyTask(16, range(1, 7), dev, mark_len=4, extra_lens=(8, 10)), 1500
    elif a.job == "x4_lanes_labelled":
        task, updates = lb.CopyTask(8, range(1, 5), dev, enc="labelled", S=8, mark_len=3), 1500
    elif a.job == "x4_pointer":
        task, updates = lb.PointerTask(False, dev), 1500
    else:
        raise ValueError(a.job)
    updates = a.updates or updates

    torch.manual_seed(a.seed)
    net = lb.CircuitNet(task.n_in, a.hid, task.n_out, a.seed, dev, lit=task.lit)
    if setup is not None:
        setup(net)
    if a.lr_scale != 1.0:
        groups = net.groups()
        net.groups = lambda: [dict(g, lr=g["lr"] * a.lr_scale) for g in groups]
    say(f"[{a.job} s{a.seed}] lanes in {task.n_in}, out {task.n_out}, size {net.size():,}, updates {updates}")
    curve, secs = lb.train(net, task, updates, a.batch, a.seed, say, eval_every=100)
    net.refresh_rest()
    final = task.final_eval(net)
    res = dict(job=a.job, seed=a.seed, updates=updates, network="circuit", size=net.size(), lanes_in=task.n_in,
               lr_scale=a.lr_scale, seconds=round(secs, 1), curve=curve, final=final)
    (Path(a.out) / f"{a.job}{a.tag}_s{a.seed}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    say(f"  => [{a.job} s{a.seed}] {secs:.0f}s final: {json.dumps(final)[:1200]}")
    say("exit=0")


if __name__ == "__main__":
    main()
