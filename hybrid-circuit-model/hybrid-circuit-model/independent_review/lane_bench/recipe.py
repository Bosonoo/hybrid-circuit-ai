"""Calmer-recipe test for the toy circuit (4 December 2026, late evening). Marks: pass_marks_recipe.txt.

usage:
  python -I -B -u recipe.py <name> [--task e1|e2|e6] [--seed 1] [--updates 4000] [recipe options]
  python -I -B -u recipe.py selftest      (checks that the default options train exactly as lane_bench.train does)

With no recipe options this is the champion's recipe exactly as lane_bench.train runs it. lane_bench.py is
imported, not changed. Every run also keeps a running average of the weights and checks that averaged circuit at
the same moments ("avg_" in the curve, "final_avg" at the end).
"""
import argparse
import collections
import contextlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import lane_bench as lb  # noqa: E402
from model.circuit import K_MAX  # noqa: E402  (lane_bench has put the project folder on the path)


def make_task(name, dev):
    if name == "e1":                                             # copy-typing, the mark is on 4-symbol words
        return lb.CopyTask(16, range(1, 7), dev, mark_len=4, extra_lens=(8, 10))
    if name == "e2":                                             # one lane per symbol, the mark is on 3-symbol words
        return lb.CopyTask(8, range(1, 5), dev, enc="labelled", S=8, mark_len=3)
    if name == "e6":                                             # pointer from raw pixels
        return lb.PointerTask(False, dev)
    raise ValueError(name)


def score_key(task):
    return "on_target_pct" if isinstance(task, lb.PointerTask) else "words_right_pct"


@contextlib.contextmanager
def swapped(net, params, values, refresh=True):
    """Put other values into the circuit for a moment (the averaged weights), then put the real ones back.
    refresh=False keeps the resting start as it is (the frozen start, --rest-every 0)."""
    keep = [p.detach().clone() for p in params]
    with torch.no_grad():
        for p, v in zip(params, values):
            p.copy_(v)
    if refresh:
        net.refresh_rest()
    try:
        yield
    finally:
        with torch.no_grad():
            for p, k in zip(params, keep):
                p.copy_(k)
        if refresh:
            net.refresh_rest()


def train(net, task, a, say, hook=None, stop_after=None):
    """hook(u, net, task, gen, n_sub) is called at the top of every update, before anything else happens in it
    (it must leave the circuit as it found it). stop_after ends the run early. Both are for the autopsy only."""
    frozen = a.rest_every == 0                                   # frozen start: the resting state is computed once
    if frozen:
        net.refresh_rest()
    if a.start == "flat":                                       # the simplest fixed start (added afterwards)
        assert frozen, "--start flat needs --rest-every 0"
        flat = net.rest.clone()
        flat[:, task.n_in:] = 0.5                                # inner and output points at the middle voltage
        net.rest = flat
    gen = torch.Generator(device=task.dev).manual_seed(1000 + a.seed)
    pick = np.random.default_rng(a.seed).integers(0, 2, a.updates + 1)
    mult = [float(m) for m in a.lr_mult.split(",")]
    groups = net.groups()
    assert len(mult) == len(groups)
    opt = torch.optim.Adam([dict(g, lr=g["lr"] * m, base_lr=g["lr"] * m) for g, m in zip(groups, mult)],
                           betas=(a.beta1, a.beta2), eps=a.eps, amsgrad=a.amsgrad)
    params = [p for grp in opt.param_groups for p in grp["params"]]
    avg = [torch.zeros_like(p) for p in params]
    avg_n = 0
    last = [[p.detach().clone() for p in grp["params"]] for grp in opt.param_groups]
    span = round(1.0 - a.decay_start, 12)
    curve, recent, t0 = [], collections.deque(maxlen=25), time.perf_counter()
    gn_hist = collections.deque(maxlen=100)
    tr_loss, tr_gn, tr_thr = [], [], []

    for u in range(a.updates):
        frac = u / max(1, a.updates)
        decay = 1.0 if frac < a.decay_start else 0.5 * (1.0 + math.cos(math.pi * (frac - a.decay_start) / span))
        for grp in opt.param_groups:
            grp["lr"] = grp["base_lr"] * (a.floor + (1.0 - a.floor) * decay)
        if a.substeps == "mix":
            n_sub = lb.substeps(net, task, pick[u])
        else:
            n_sub = task.S if task.S > 1 else int(a.substeps)
        if hook is not None:
            hook(u, net, task, gen, n_sub)
        if not frozen and u % a.rest_every == 0:
            net.refresh_rest()
        opt.zero_grad(set_to_none=True)
        loss = task.train_loss(net, a.batch, gen, n_sub)
        loss.backward()
        thr = a.clip
        if a.rel_clip > 0.0 and len(gn_hist) >= 20:
            thr = min(a.clip, a.rel_clip * float(np.median(gn_hist)))
        gn = float(torch.nn.utils.clip_grad_norm_(net.parameters(), thr))
        gn_hist.append(gn)
        opt.step()
        avg_n += 1
        with torch.no_grad():
            for e, p in zip(avg, params):
                e.mul_(a.avg).add_(p.detach(), alpha=1.0 - a.avg)
        lv = float(loss.item())
        recent.append(lv)
        tr_loss.append(round(lv, 4))
        tr_gn.append(round(gn, 4))
        tr_thr.append(round(thr, 4))

        if (u + 1) % a.eval_every == 0 or u + 1 == a.updates:
            if not frozen:
                net.refresh_rest()
            m = task.quick_eval(net)
            row = dict(update=u + 1, loss=round(float(np.mean(recent)), 4), **m)
            with swapped(net, params, [e / (1.0 - a.avg ** avg_n) for e in avg], refresh=not frozen):
                row.update({f"avg_{k}": v for k, v in task.quick_eval(net).items()})
            w = slice(-a.eval_every, None)
            g_win, t_win, l_win = np.array(tr_gn[w]), np.array(tr_thr[w]), np.array(tr_loss[w])
            row.update(grad_median=round(float(np.median(g_win)), 4), grad_max=round(float(g_win.max()), 4),
                       clipped_pct=round(100.0 * float((g_win > t_win).mean()), 1), loss_max=round(float(l_win.max()), 4),
                       rate=round(a.floor + (1.0 - a.floor) * decay, 4),
                       out_scale=round(float(net.beta.detach()), 3),
                       in_gain=round(float(K_MAX * torch.sigmoid(net.in_gain.detach())), 4))
            moved = []
            with torch.no_grad():
                for gi, grp in enumerate(opt.param_groups):      # how far each group of settings moved since the last check
                    sq = sum(float(((p.detach() - q) ** 2).sum()) for p, q in zip(grp["params"], last[gi]))
                    n = sum(p.numel() for p in grp["params"])
                    moved.append(round(math.sqrt(sq / n), 5))
                    last[gi] = [p.detach().clone() for p in grp["params"]]
            row["moved"] = moved
            curve.append(row)
            key = score_key(task)
            say(f"    upd {u + 1:5d}/{a.updates} loss={row['loss']:.4f} {key}={m[key]} avg={row['avg_' + key]} "
                f"grad med {row['grad_median']} max {row['grad_max']} clipped {row['clipped_pct']}% | "
                f"{time.perf_counter() - t0:.0f}s")
        if stop_after is not None and u + 1 >= stop_after:
            break
    trace = dict(loss=tr_loss, grad_norm=tr_gn)
    return curve, time.perf_counter() - t0, params, [e / (1.0 - a.avg ** max(1, avg_n)) for e in avg], trace


def options():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--task", default="e1")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=4000)
    ap.add_argument("--hid", type=int, default=256)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default=str(HERE / "results" / "recipe"))
    ap.add_argument("--eval-every", type=int, default=100)
    # the recipe (defaults = the champion's recipe as lane_bench.train runs it)
    ap.add_argument("--decay-start", type=float, default=0.8, help="share of the run at full rate before the wind-down")
    ap.add_argument("--floor", type=float, default=0.1, help="the rate the wind-down ends at, as a share of the full rate")
    ap.add_argument("--lr-mult", default="1,1,1", help="rate multipliers: link weights, gates+capacitors, the rest")
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--beta2", type=float, default=0.999)
    ap.add_argument("--eps", type=float, default=1e-8)
    ap.add_argument("--amsgrad", action="store_true")
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--rel-clip", type=float, default=0.0, help="clip at this many times the median gradient of the last 100 updates")
    ap.add_argument("--substeps", default="mix", help="mix (2 or 4 at random), or a fixed number")
    ap.add_argument("--rest-every", type=int, default=10,
                    help="how often the resting state is recomputed; 0 = once before the first update, then never")
    ap.add_argument("--start", default="rest", choices=["rest", "flat"],
                    help="rest = the circuit's own resting state; flat = inner and output points all at 0.5 V, "
                         "input wires at their rest (needs --rest-every 0)")
    ap.add_argument("--avg", type=float, default=0.99, help="the running average keeps this share of itself each update")
    return ap


def selftest():
    """Default options must train exactly as lane_bench.train does (same numbers, same final weights)."""
    ok = True
    for task_name, updates in (("e1", 40), ("e6", 20)):
        a = options().parse_args(["selftest", "--task", task_name, "--updates", str(updates), "--hid", "48",
                                  "--batch", "32", "--eval-every", "10"])
        nets, curves = [], []
        for which in ("lane_bench", "recipe"):
            task = make_task(task_name, a.device)
            torch.manual_seed(a.seed)
            net = lb.CircuitNet(task.n_in, a.hid, task.n_out, a.seed, a.device, lit=task.lit)
            if which == "lane_bench":
                curve, _ = lb.train(net, task, a.updates, a.batch, a.seed, lambda m: None, eval_every=a.eval_every)
            else:
                curve, _, _, _, _ = train(net, task, a, lambda m: None)
            nets.append(net)
            curves.append(curve)
        key = score_key(make_task(task_name, a.device))
        worst = max(float((p.detach().double() - q.detach().double()).abs().max())
                    for p, q in zip(nets[0].parameters(), nets[1].parameters()))
        same_curve = all(x["loss"] == y["loss"] and x[key] == y[key] for x, y in zip(curves[0], curves[1]))
        print(f"selftest {task_name}: largest weight difference {worst:.3e}, curves identical: {same_curve}, "
              f"losses {[c['loss'] for c in curves[1]]}", flush=True)
        ok = ok and worst == 0.0 and same_curve
    print("selftest PASS" if ok else "selftest FAIL", flush=True)
    return 0 if ok else 1


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        torch.set_num_threads(2)
        sys.exit(selftest())
    a = options().parse_args()
    torch.set_num_threads(a.threads)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    def say(msg):
        print(msg, flush=True)

    torch.manual_seed(a.seed)
    task = make_task(a.task, a.device)
    net = lb.CircuitNet(task.n_in, a.hid, task.n_out, a.seed, a.device, lit=task.lit)
    recipe = dict(decay_start=a.decay_start, floor=a.floor, lr_mult=a.lr_mult, beta1=a.beta1, beta2=a.beta2, eps=a.eps,
                  amsgrad=a.amsgrad, clip=a.clip, rel_clip=a.rel_clip, substeps=a.substeps, rest_every=a.rest_every,
                  avg=a.avg, batch=a.batch)
    if a.start != "rest":
        recipe["start"] = a.start
    say(f"[{a.task} {a.name} s{a.seed}] lanes in {task.n_in}, out {task.n_out}, size {net.size():,}, {a.updates} updates, {recipe}")
    curve, secs, params, avg, trace = train(net, task, a, say)
    frozen = a.rest_every == 0
    if not frozen:
        net.refresh_rest()
    final = task.final_eval(net)
    with swapped(net, params, avg, refresh=not frozen):
        final_avg = task.final_eval(net)
    res = dict(name=a.name, task=a.task, seed=a.seed, updates=a.updates, inner_points=a.hid, device=a.device,
               recipe=recipe, size=net.size(), seconds=round(secs, 1), score_key=score_key(task),
               mark_len=getattr(task, "mark_len", None), curve=curve, final=final, final_avg=final_avg, trace=trace)
    path = out_dir / f"{a.task}_{a.name}_s{a.seed}.json"
    path.write_text(json.dumps(res), encoding="utf-8")
    say(f"  => [{a.task} {a.name} s{a.seed}] {secs:.0f}s final: {json.dumps(final)[:700]}")
    say("exit=0")


if __name__ == "__main__":
    main()
