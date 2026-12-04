"""Step 1 of the plan: the first set of lane tests again, with one fixed start (5 December 2026).
Marks: pass_marks_step1.txt.

usage:
  python -I -B -u step1.py <run> [--seed 1] [--updates 1500] [--start rest|flat|old] [--out <folder>]
  python -I -B -u step1.py selftest     (with the old start this trains exactly as lane_bench.py does, on all 15 runs)

<run> is one of the circuit runs of lane_bench.conditions:
  e1  e2.labelled  e2.binary  e2.level  e2.pulse  e3.labelled16  e3.dials4x4  e3.labelled64  e3.dials8x8  e4
  e5.both_always  e5.port_dropout  e5.general_only  e6  e7

--start rest   the starting pattern is worked out once, before the first update, and never again (the picked recipe)
--start flat   every inner and output point starts at 0.5 V (worked out never; in hardware, a reset line)
--start old    the bench as it was: worked out again every 10 updates (for the self-check only)

lane_bench.py and recipe.py are imported, not changed. The training loop is recipe.train, which with the old start
is lane_bench.train exactly. Results are written in the layout lane_bench.py uses, one file per run, so that
digest.py can print them:   python -I -B digest.py results/step1/rest
"""
import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import lane_bench as lb  # noqa: E402
import recipe as rc  # noqa: E402

RUNS = ("e1", "e2.labelled", "e2.binary", "e2.level", "e2.pulse", "e3.labelled16", "e3.dials4x4", "e3.labelled64",
        "e3.dials8x8", "e4", "e5.both_always", "e5.port_dropout", "e5.general_only", "e6", "e7")


def maker(run, dev):
    """(experiment, the run's name in lane_bench, task maker) for one circuit run of the first set."""
    exp, _, sub = run.partition(".")
    want = f"{sub}/circuit" if sub else "circuit"
    for name, kind, make in lb.conditions(exp, dev):
        if name == want and kind == "circuit":
            return exp, sub, name, make
    raise ValueError(f"no such run: {run}")


def score_key(task):
    """The score a run's mark is about, as it is named in the checks made every 100 updates."""
    if isinstance(task, lb.PointerTask):
        return "on_named_target_pct" if task.named else "on_target_pct"
    if task.enc == "both":
        return "port_off_words_right_pct"
    if task.out == "dials":
        return "symbols_right_pct"
    return "words_right_pct"


rc.score_key = score_key        # recipe.train only prints this score at each check; nothing it computes depends on it


def recipe_args(run, seed, updates, start, hid, batch, eval_every, dev):
    argv = [run, "--seed", str(seed), "--updates", str(updates), "--hid", str(hid), "--batch", str(batch),
            "--eval-every", str(eval_every), "--device", dev, "--rest-every", "10" if start == "old" else "0"]
    if start == "flat":
        argv += ["--start", "flat"]
    return rc.options().parse_args(argv)


def build(run, seed, hid, dev):
    exp, sub, name, make = maker(run, dev)
    torch.manual_seed(seed)                                     # the same order of events as lane_bench.main
    task = make()
    net = lb.CircuitNet(task.n_in, hid, task.n_out, seed, dev, lit=task.lit)
    return exp, sub, name, task, net


def selftest():
    """With the old start, every one of the 15 runs must train exactly as lane_bench.train does."""
    ok = True
    for run in RUNS:
        nets, curves = [], []
        for which in ("lane_bench", "step1"):
            exp, sub, name, task, net = build(run, 1, 48, "cpu")
            if which == "lane_bench":
                curve, _ = lb.train(net, task, 20, 32, 1, lambda m: None, eval_every=10)
            else:
                a = recipe_args(run, 1, 20, "old", 48, 32, 10, "cpu")
                curve, _, _, _, _ = rc.train(net, task, a, lambda m: None)
            nets.append(net)
            curves.append(curve)
        key = score_key(task)
        worst = max(float((p.detach().double() - q.detach().double()).abs().max())
                    for p, q in zip(nets[0].parameters(), nets[1].parameters()))
        same = all(x["loss"] == y["loss"] and x[key] == y[key] for x, y in zip(curves[0], curves[1]))
        print(f"selftest {run:16s} largest weight difference {worst:.3e}, checks identical: {same}, "
              f"losses {[c['loss'] for c in curves[1]]}, {key} {[c[key] for c in curves[1]]}", flush=True)
        ok = ok and worst == 0.0 and same
    print("selftest PASS" if ok else "selftest FAIL", flush=True)
    return 0 if ok else 1


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        torch.set_num_threads(2)
        sys.exit(selftest())
    ap = argparse.ArgumentParser()
    ap.add_argument("run", choices=RUNS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=1500)
    ap.add_argument("--start", default="rest", choices=["rest", "flat", "old"])
    ap.add_argument("--hid", type=int, default=256)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default="")
    o = ap.parse_args()
    torch.set_num_threads(o.threads)
    folder = o.start if o.updates == 1500 else f"{o.start}_{o.updates}"
    out_dir = Path(o.out) if o.out else HERE / "results" / "step1" / folder
    out_dir.mkdir(parents=True, exist_ok=True)

    def say(msg):
        print(msg, flush=True)

    a = recipe_args(o.run, o.seed, o.updates, o.start, o.hid, o.batch, 100, o.device)
    exp, sub, name, task, net = build(o.run, o.seed, o.hid, o.device)
    say(f"[{o.run} s{o.seed} start={o.start}] lanes in {task.n_in}, out {task.n_out}, size {net.size():,}, "
        f"{o.updates} updates, start worked out {'every 10 updates' if o.start == 'old' else 'once'}")
    curve, secs, params, avg, trace = rc.train(net, task, a, say)
    frozen = a.rest_every == 0
    if not frozen:
        net.refresh_rest()
    final = task.final_eval(net)
    with rc.swapped(net, params, avg, refresh=not frozen):
        final_avg = task.final_eval(net)
    res = dict(experiment=exp, seed=o.seed, updates=o.updates, batch=o.batch, inner_points=o.hid, start=o.start,
               device=o.device,
               runs={name: dict(network="circuit", size=net.size(), lanes_in=task.n_in, lanes_out=task.n_out,
                                seconds=round(secs, 1), updates=o.updates, score_key=score_key(task), curve=curve,
                                final=final, final_avg=final_avg, trace=trace)})
    path = out_dir / f"{exp}_s{o.seed}{'_' + sub if sub else ''}.json"
    path.write_text(json.dumps(res), encoding="utf-8")
    say(f"  => [{o.run} s{o.seed} start={o.start}] {secs:.0f}s final: {json.dumps(final)[:900]}")
    say("exit=0")


if __name__ == "__main__":
    main()
