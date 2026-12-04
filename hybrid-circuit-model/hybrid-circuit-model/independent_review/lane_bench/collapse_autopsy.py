"""Autopsy of a collapse: replay a finished recipe run and watch the circuit's resting state around the collapse.

usage: python -I -B -u collapse_autopsy.py [--name base] [--seed 1] [--from 1780] [--stop 2125]

Only for runs made with the default recipe options (the baseline). The replay uses recipe.train unchanged, with
a hook that looks but does not touch. It must reproduce the stored loss of every update, or its findings are void.

At the top of every update from --from on, before the bench does anything, it records
  - the resting start in use (old), and the resting start the current settings would give (new)
  - the loss of that update's own practice batch from the old start and from the new start
  - how far the new start is from the old one, and how far it moved since the update before
On updates where the bench recomputes the start it also settles the circuit 100 times longer, to see how far
the bench's "resting state" (300 ms of settling from 0.5) is from a true rest.

Writes results/recipe/autopsy_<name>_s<seed>.json and ..._rest.npz (the old and new starts, update by update).
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import lane_bench as lb  # noqa: E402
import recipe as rc  # noqa: E402

A = sys.argv[1:]


def opt(flag, default):
    return A[A.index(flag) + 1] if flag in A else default


def main():
    name, seed = opt("--name", "base"), int(opt("--seed", 1))
    lo, stop = int(opt("--from", 1780)), int(opt("--stop", 2125))
    out = HERE / "results" / "recipe"
    stored = json.loads((out / f"e1_{name}_s{seed}.json").read_text(encoding="utf-8"))
    a = rc.options().parse_args([name, "--task", "e1", "--seed", str(seed), "--updates", str(stored["updates"])])
    for k, v in stored["recipe"].items():                        # the replay only covers the default recipe
        assert getattr(a, k) == v, f"{k}: stored {v}, replay {getattr(a, k)}"
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    task = rc.make_task(a.task, a.device)
    net = lb.CircuitNet(task.n_in, a.hid, task.n_out, a.seed, a.device, lit=task.lit)
    n_in, n_hid = task.n_in, a.hid

    rows, olds, news, prev = [], [], [], [None]

    def kind(i):
        return "input wire" if i < n_in else ("inner point" if i < n_in + n_hid else "output point")

    def hook(u, net, task, gen, n_sub):
        if u < lo or net.rest is None:
            return
        old = net.rest
        new = net.rest_state(1)
        g2 = torch.Generator(device=task.dev)
        g2.set_state(gen.get_state())                            # the same batch the update is about to practise on
        b = task.batch(a.batch, g2, task.lens, held=False, port_p=task.port_p)
        with torch.no_grad():
            loss_old = float(task.loss(net, lb.forward_open(net, b["x"], n_sub), b))
            net.rest = new
            loss_new = float(task.loss(net, lb.forward_open(net, b["x"], n_sub), b))
            net.rest = old
        gap = (new - old)[0].abs()
        row = dict(update=u + 1, recomputed=bool(u % a.rest_every == 0), steps_per_beat=int(n_sub),
                   loss_old_start=round(loss_old, 4), loss_new_start=round(loss_new, 4),
                   gap_max=round(float(gap.max()), 4), gap_mean=round(float(gap.mean()), 5),
                   gap_over_005=int((gap > 0.05).sum()), gap_over_02=int((gap > 0.2).sum()))
        if prev[0] is not None:
            mv = (new - prev[0])[0].abs()
            row.update(moved_max=round(float(mv.max()), 4), moved_over_005=int((mv > 0.05).sum()),
                       moved_over_02=int((mv > 0.2).sum()))
        if row["recomputed"]:
            long = net.rest_state(1, n_steps=3000)               # 30 s of settling instead of 0.3 s
            sg = (long - new)[0].abs()
            row.update(settle_gap_max=round(float(sg.max()), 4), settle_gap_over_005=int((sg > 0.05).sum()))
            if float(gap.max()) > 0.05:
                C = net.P.C.detach().double().cpu().numpy()
                top = torch.argsort(gap, descending=True)[:12].tolist()
                row["top_movers"] = [dict(point=i, kind=kind(i), old=round(float(old[0, i]), 3),
                                          new=round(float(new[0, i]), 3), capacitor=round(float(C[i]), 4)) for i in top]
        rows.append(row)
        olds.append(old[0].detach().cpu().numpy().copy())
        news.append(new[0].detach().cpu().numpy().copy())
        prev[0] = new

    def say(msg):
        print(msg, flush=True)

    _, secs, _, _, trace = rc.train(net, task, a, say, hook=hook, stop_after=stop)

    mine, theirs = trace["loss"], stored["trace"]["loss"][:len(trace["loss"])]
    bad = [i for i, (x, y) in enumerate(zip(mine, theirs)) if x != y]
    same = not bad
    say(f"replay of e1 {name} s{seed}: {len(mine)} updates in {secs:.0f}s; "
        + ("every update's loss matches the stored run" if same else
           f"MISMATCH from update {bad[0] + 1} on ({len(bad)} updates differ): findings void"))

    np.savez_compressed(out / f"autopsy_{name}_s{seed}_rest.npz", updates=np.array([r["update"] for r in rows]),
                        old=np.array(olds, dtype=np.float32), new=np.array(news, dtype=np.float32))
    (out / f"autopsy_{name}_s{seed}.json").write_text(json.dumps(dict(
        name=name, seed=seed, from_update=lo + 1, to_update=stop, matches_stored_run=same,
        first_mismatch_update=None if same else bad[0] + 1, n_in=n_in, inner_points=n_hid, rows=rows)), encoding="utf-8")

    say("update  recomputed steps | loss: old start, new start | gap between starts: max, points >0.05, >0.2 | "
        "new start moved since last update: max, >0.05")
    for r in rows:
        big = r["recomputed"] and r["loss_new_start"] > 2.0 * max(r["loss_old_start"], 1e-6)
        if r["recomputed"] or r.get("moved_max", 0.0) > 0.05:
            say(f"{r['update']:6d}  {'yes' if r['recomputed'] else 'no ':3s}        {r['steps_per_beat']}     | "
                f"{r['loss_old_start']:.3f}  {r['loss_new_start']:.3f} | {r['gap_max']:.3f} {r['gap_over_005']:3d} "
                f"{r['gap_over_02']:3d} | {r.get('moved_max', 0.0):.3f} {r.get('moved_over_005', 0):3d}"
                + ("   <== loss more than doubles on the new start" if big else "")
                + (f"   [true rest is up to {r['settle_gap_max']:.3f} away, {r['settle_gap_over_005']} points >0.05]"
                   if "settle_gap_max" in r else ""))
            if big:
                for t in r.get("top_movers", []):
                    say(f"          point {t['point']:3d} ({t['kind']}, capacitor {t['capacitor']}): "
                        f"{t['old']:.3f} -> {t['new']:.3f}")
    say("exit=0")


if __name__ == "__main__":
    main()
