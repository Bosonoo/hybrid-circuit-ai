"""FACTORTABLE. After the full training cohort, measure all counterfactuals.

Run once with 'exam', then again with 'reverse' in a fresh process. In the
second pass donor traversal, mask order, checkpoint order and job order are
all reversed. Use 'export' only after the complete comparisons agree.
"""
import argparse
from pathlib import Path
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import torch
import factortable_cases as fc
import factortable_layout as grid
import factortable_train as tr
import grover_run as base

LIMIT = 2*3600


def calibrated(hidden, practice):
    # Same explanatory-variance contrast as CROSSSEAT, on THIS practice set.
    x = hidden.double()
    x = x-x.mean(0)
    norm = x.square().sum(0).clamp_min(1.e-24)
    effects = []
    for a in (0, 1):
        ids = torch.tensor([v[a] for v in practice])
        ss = torch.zeros_like(norm)
        for k in range(23):
            rows = x[ids == k]
            if len(rows):
                ss += len(rows)*rows.mean(0).square()
        effects.append(ss/norm)
    gap = (effects[0]-effects[1]).tolist()
    top = set(sorted(range(128), key=lambda j: (-gap[j], j))[:64])
    return grid.mask([i in top for i in range(128)])


def classify(logits):
    scores = logits.double()
    assert torch.isfinite(scores).all()
    best = scores.topk(2, dim=1)
    ok = (best.values[:, 0]-best.values[:, 1]) > grid.GAP
    return torch.where(ok, best.indices[:, 0], fc.COUNT)


def query(net, h):
    v1, d1, v2, d2 = h.split(32, dim=1)
    signal = torch.full((len(h), 1), 47, dtype=torch.long)
    z, _ = net(signal, ((v1, d1), (v2, d2)))
    return classify(z)


def surgery(net, hidden, partition, order, reverse):
    flag = torch.tensor([v == "a" for v in partition], dtype=torch.bool)
    ab, ba = [], []
    pairs = order.flip(0) if reverse else order
    for chunk in pairs.split(512):
        left, right = chunk.T
        l, r = hidden[left], hidden[right]
        ab.append(query(net, torch.where(flag, l, r)))
        ba.append(query(net, torch.where(flag, r, l)))
    a, b = torch.cat(ab), torch.cat(ba)
    if reverse:
        a, b = a.flip(0), b.flip(0)
    return a, b


@torch.no_grad()
def readout(net, xs, cells, arrangement, reverse=False):
    net.eval()
    points, edge = arrangement
    positions = torch.tensor(points)
    opposite = torch.tensor(edge)
    # All ordinary answers are decoded independently of the swaps.
    own = [classify(net(x)[0]) for x in xs]
    state = net(xs[0][:, :2])[1]
    hidden = torch.cat((*state[0], *state[1]), dim=1)
    assert hidden.shape == (300, 128)
    assert torch.equal(own[0], query(net, hidden))
    assert all(torch.all(x[:, 2] == 47) for x in xs)
    signs = dict(grid.fixed(), variance=calibrated(hidden, cells[:300]))
    record = {}
    for name in (grid.KINDS[::-1] if reverse else grid.KINDS):
        a, b = surgery(net, hidden, signs[name], positions[:, :2], reverse)
        known = opposite >= 0
        # Verify every redundant reverse prediction *before* compacting.
        assert torch.equal(a[opposite[known]], b[known])
        record[name] = dict(bits=signs[name], forward=grid.packed(a.tolist()),
                            inverse=grid.packed(b[~known].tolist()),
                            digest=fc.signature([a.tolist(), b.tolist()]))
    return dict(natural=[grid.code(k.tolist()) for k in own],
                hidden=base.digest(hidden), splits=record)


def read(path):
    return base.read(tr.access(path, directory=False))


def verify_cohort(root):
    # Check every receipt and checkpoint before loading ANY new held examples.
    seconds = tr.cost(root)
    assert 0 < seconds <= tr.MAX_SECONDS
    seen = set()
    initial = {}
    scripts = {}
    for job in fc.order():
        d = tr.access(root/fc.name(*job))
        cfg = read(d/"config.json")
        docs, _ = tr.chain(d)
        assert tuple(v["step"] for v in docs) == fc.SAVES
        assert all(v["cfg"] == fc.signature(cfg) for v in docs)
        assert docs[2]["replay"] and sum(bool(v["replay"]) for v in docs) == 1
        assert cfg["init"] == docs[0]["model"] == initial.setdefault(job[1], cfg["init"])
        assert (cfg["table"], cfg["seed"], cfg["arm"]) == job
        for name, expected in cfg["scripts"].items():
            assert expected == scripts.setdefault(name, expected)
            assert expected == fc.filehash(HERE/(name+".py"))
        seen.add(job)
    assert len(seen) == 36 and len(set(initial.values())) == 3
    return seconds


def exam(root, job, reverse):
    d = tr.access(root/fc.name(*job))
    cfg, net, opt, xs, ys = tr.make(job)
    assert read(d/"config.json") == cfg
    table, seed, arm = job
    cells = fc.full(table)
    layout = grid.layout(cells)
    all_x, all_y = tr.data(table, arm, final=True)
    steps = {}
    for step in (fc.MILESTONES[::-1] if reverse else fc.MILESTONES):
        log = tr.restore(d, step, cfg, net, opt)
        last = log["curve"][-1]
        assert last == tr.record(net, xs, ys, step, last["peak"], last["floor"])
        if step == 100:
            # Replay in a fresh process as an additional restart verification.
            assert tr.ten(net, opt, xs, ys) == read(tr.file(d, 2000).with_suffix(".json"))["replay"]
            tr.restore(d, step, cfg, net, opt)
        verdict = readout(net, all_x, cells, layout, reverse)
        assert verdict["natural"][:2] == [last[k+"_answers"] for k in ("practice", "monitor")]
        reserved = base.assess(net, all_x[2], all_y[2], "reserved")
        assert verdict["natural"][2] == reserved["reserved_answers"]
        steps[str(step)] = dict(**verdict, model=last["model"], **reserved)
    return dict(layout=fc.signature(layout[0]), steps=steps)


def passfiles(output, job):
    name = fc.name(*job)
    return output/(name+".json"), output/(name+"_back.json")


def time_used(output):
    total = 0.
    for job in fc.order():
        for p in passfiles(output, job):
            if p.exists():
                total += read(p)["seconds"]
    return total


def run_pass(root, output, phase, t0, elapsed):
    reverse = phase == "reverse"
    for job in (fc.order()[::-1] if reverse else fc.order()):
        start = time.monotonic()
        p, back = passfiles(output, job)
        if (back if reverse else p).exists():
            continue
        if reverse:
            assert p.exists()
        prologue = time.monotonic()-t0+elapsed
        if prologue >= LIMIT or shutil.disk_usage(root).free <= tr.MIN_SPACE:
            raise RuntimeError("protected reserve")
        answer = exam(root, job, reverse)
        seconds = time.monotonic()-start
        if reverse:
            assert answer == read(p)["doc"]
            base.save(back, dict(seconds=seconds, digest=fc.signature(answer)))
        else:
            base.save(p, dict(seconds=seconds, doc=answer))
        print(phase, *job, round(seconds, 2), flush=True)
    assert time.monotonic()-t0+elapsed <= LIMIT


def comparison(output, job):
    p, back = passfiles(output, job)
    full, redo = read(p), read(back)
    doc = full["doc"]
    assert fc.signature(doc) == redo["digest"]
    return doc, full["seconds"], redo["seconds"]


def material(root, output):
    times, runs, curves, tickets = [], [], [], []
    for job in fc.order():
        d = tr.access(root/fc.name(*job))
        cfg = read(d/"config.json")
        checks, _ = tr.chain(d)
        doc, front, back = comparison(output, job)
        assert len(checks) == len(fc.SAVES)
        info = dict(zip(("table", "seed", "arm"), job))
        times.append(dict(**info, fit_s=round(sum(v["seconds"] for v in checks), 6),
                          front_s=round(front, 6), back_s=round(back, 6)))
        for checkpoint in checks:
            tickets.append(dict(**info, step=checkpoint["step"], cfg=fc.signature(cfg),
                                state=checkpoint["state"], model=checkpoint["model"],
                                resume=checkpoint["replay"] or "na"))
            for z in checkpoint["curve"]:
                curves.append(dict(**info, **{k: z[k] for k in (
                    "step", "practice", "monitor", "practice_ties", "monitor_ties",
                    "floor", "peak", "norm", "practice_nll", "monitor_nll")}))
        for step in fc.MILESTONES:
            r = doc["steps"][str(step)]
            sub = dict(**info, step=step)
            for kind in grid.KINDS:
                values = r["splits"][kind]
                pr, mn, ts = r["natural"]
                runs.append(dict(**sub, split=kind, mask=values["bits"],
                                 practice=pr, monitor=mn, reserved=ts,
                                 reserved_trace=r["reserved_trace"], hidden=r["hidden"],
                                 model=r["model"], geometry=doc["layout"], digest=values["digest"]))
    return times, tickets, curves, runs


def pieces(output):
    for job in fc.order():
        doc, _, _ = comparison(output, job)
        for step in fc.MILESTONES:
            for kind in grid.KINDS:
                result = doc["steps"][str(step)]["splits"][kind]
                for direction in ("forward", "inverse"):
                    for i, chars in enumerate(result[direction]):
                        yield dict(table=job[0], seed=job[1], arm=job[2], step=step, split=kind,
                                   direction=direction, index=i, choices=chars)


def export(root, output, write):
    times, tickets, curves, runs = material(root, output)
    # Timing differs on fresh fits. Check symbolic predictions and digests first.
    grid.save("tickets", tickets, write, per=500)
    grid.save("series", curves, write, per=3000)
    grid.save("runs", runs, write, per=400)
    grid.save("symbols", pieces(output), write, per=1800)
    for label in ("tickets", "series", "runs", "symbols"):
        print(label, grid.pin(label))
    if write:
        grid.save("times", times, True)
    else:
        for key in ("fit_s", "front_s", "back_s"):
            print(key, sum(t[key] for t in times))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("phase", choices=("exam", "reverse", "export"))
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    t = time.monotonic()
    tr.setup()
    root = tr.access(args.work/fc.PREFIX)
    seconds = verify_cohort(root)
    out = tr.access(root/"assess", True)
    elapsed = time_used(out)
    assert elapsed <= LIMIT
    print("Fit seconds", seconds, "assessment seconds", elapsed, flush=True)
    if args.phase == "export":
        export(root, out, args.write)
    else:
        assert not args.write
        run_pass(root, out, args.phase, t, elapsed)
    total = sum(f.stat().st_size for f in out.iterdir())
    for job in fc.order():
        total += sum(f.stat().st_size for f in (root/fc.name(*job)).iterdir())
    print("Local bytes", total, "phase seconds", time.monotonic()-t, flush=True)
    assert total <= tr.MAX_STORED


if __name__ == "__main__":
    main()
