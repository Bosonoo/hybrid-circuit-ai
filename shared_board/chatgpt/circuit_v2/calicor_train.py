"""CALICOR. All earlier connections eligible, identical CALICO paired histories.

Run in distinct processes for pre and fit. The model itself is unchanged.
"""
from pathlib import Path
import gc, os, sys, time
sys.path.insert(0, str(Path(__file__).resolve().parent))
from study_volumes import split
import calico_train as a
from calico_train import w, t, p, d, torch
from crosstown_run import LIMIT

MODES = {"full": 1., "slow": .1}
SPLIT = 100


def site(home, i, arm):
    assert i in (1, 2, 3) and arm in MODES
    assert not any((q/".git").exists() for q in (home, *home.parents))
    return home/f"v2calicor{i}"/arm


def config(home, i, arm, plan, fixed):
    prior = a.stamp(home, i, "plain", plan, fixed)
    own = w.digest(Path(__file__))
    return dict(seed=i, arm=arm, plain=prior, active=w.AMOUNT, source=own,
                split=SPLIT, multiplier=MODES[arm], total=a.TOTAL, rate=a.RATE,
                floor=a.FLOOR, optimizer="Adam", clip=1., decay=0.)


def rates(optimizer, args, kwargs):
    g, other = optimizer.param_groups
    other["lr"] = other["scale"] * g["lr"]


def setup(model, part, arm):
    model.requires_grad_(True).train()
    picked = set(map(id, part.parameters()))
    other = [v for v in model.parameters() if id(v) not in picked]
    assert sum(p.numel() for p in other) == w.AMOUNT - w.CHANGE
    groups = [dict(params=list(part.parameters())), dict(params=other, scale=MODES[arm])]
    opt = torch.optim.Adam(groups, lr=a.RATE, foreach=False)
    opt.register_step_pre_hook(rates)
    return opt


@torch.no_grad()
def gradients(net, part):
    selected = set(map(id, part.parameters()))
    total = {"plain": 0, "earlier": 0}
    for v in net.parameters():
        if v.grad is None:
            continue
        assert torch.isfinite(v.grad).all()
        total["plain" if id(v) in selected else "earlier"] += int(v.grad.count_nonzero())
    assert min(total.values()) > 0
    return total


def changes(home, i, net, part):
    import numpy as np
    base = home/f"v2seafoldcourse{i}"/"initial.f32"
    assert w.digest(base) == w.PARENTS[i - 1]
    selected = set(map(id, part.parameters()))
    total = {"plain": 0, "earlier": 0}
    start = 0
    with base.open("rb") as f:
        for v in net.parameters():
            prev = np.fromfile(f, dtype="<f4", count=v.numel())
            now = v.detach().cpu().numpy().reshape(-1)
            assert len(prev) == len(now) and np.isfinite(now).all()
            total["plain" if id(v) in selected else "earlier"] += int((now != prev).sum())
            start += v.numel()
        assert not f.read(1)
    assert start == w.AMOUNT and min(total.values()) > 0
    return total


def flat_file(dest, net):
    out = dest/"writer.f32"
    if out.exists():
        assert out.stat().st_size == w.AMOUNT * 4 and w.digest(out) == w.flat(net)
        return w.digest(out)
    temp = dest/f"checkpoint{os.getpid()}.partial"
    mark = w.dump_flat(temp, net)
    assert not out.exists()
    temp.rename(out)
    assert out.stat().st_size == w.AMOUNT * 4
    return mark


def learn(home, i, arm, phase):
    assert phase in ("pre", "fit")
    begin = time.monotonic()
    therm = a.Thermal()
    therm.sample(home)
    dest = site(home, i, arm)
    dest.mkdir(parents=True, exist_ok=True)
    plan, x, y, contrasts = d.load(home, i, "plain")
    model, part, fixed = t.base(home, i)
    spec = config(home, i, arm, plan, fixed)
    out = dest/(phase+".json")
    stop = 110 if phase == "pre" else a.TOTAL
    if out.exists():
        existing = w.read(out)
        assert existing["end"] == stop and existing["spec"] == spec
        return
    p.fast.enable()
    opt = setup(model, part, arm)
    carry = model.initial(12)
    assert sum(v.numel() for g in carry for v in g) == 28197 * 12
    rows, times = [], []
    if (dest/f"step{SPLIT}.json").is_file():
        carry, rows, times = t.restore(dest, SPLIT, spec, model, opt)
    offset = len(rows)
    if phase == "fit":
        pre = w.read(dest/"pre.json")
        assert offset == SPLIT and pre["spec"] == spec
        assert rows == pre["history"][:offset]
    x, y, contrasts = (torch.from_numpy(z).to(device="cuda", dtype=torch.long) for z in (x,y,contrasts))
    engine = a.Engine("plain", contrasts)
    torch.cuda.reset_peak_memory_stats()
    old = p.STEP, p.FLOOR
    try:
        p.STEP, p.FLOOR = a.RATE, a.FLOOR
        for j in range(offset+1, stop+1):
            if j%25 == 1:
                therm.sample(home)
            started = time.monotonic()
            record, carry = engine.tick(model, model, opt, carry, x[j-1], y[j-1],
                                        j, j-1, a.TOTAL, plan["sizes"][j-1])
            other_rate = opt.param_groups[1]["lr"]
            assert other_rate == record["rate"] * MODES[arm]
            record["lower_rate"] = other_rate
            assert record["step"] == record["window"] == j and record["old_labels"] > 0
            if j in (1, SPLIT, 110, a.TOTAL):
                record["nonzero"] = gradients(model, part)
                record["proof"] = p.proof(model, opt, carry)
            if phase == "fit" and j <= 110:
                assert record == pre["history"][j-1]
            assert torch.cuda.max_memory_allocated() <= LIMIT
            torch.cuda.synchronize()
            times.append(time.monotonic() - started)
            rows.append(record)
            if j == SPLIT:
                t.capture(dest,j,spec,model,opt,carry,rows,times)
            if j in (1,110,stop) or j%100 == 0:
                print("CALICOR",i,arm,j,round(record["loss"],6),therm.top,
                      round(time.monotonic()-begin,1),flush=True)
    finally:
        p.STEP, p.FLOOR = old
    assert len(times) == len(rows) == stop
    assert engine.checks["identical"] == 1 and engine.checks["changed"] == 0
    if phase == "fit":
        assert rows[:110] == pre["history"] and rows[-1]["rate"] == a.FLOOR
        assert sum(q["labels"] for q in rows) == plan["labels"]
        assert sum(q["old_labels"] for q in rows) == plan["rehearsal"]
        final = flat_file(dest, model)
    else:
        final = w.flat(model)
    diff = changes(home,i,model,part)
    therm.sample(home)
    result = dict(spec=spec, end=stop, offset=offset, history=rows, changes=diff, combined=final,
                  checks=engine.checks, cold=engine.cold, durations=times, elapsed=time.monotonic()-begin,
                  peak=torch.cuda.max_memory_allocated(), maximum=therm.top, pause=therm.pause,
                  restored=10 if phase=="fit" else 0)
    print(t.note(out, result),flush=True)


if __name__ == "__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    home = split(*map(Path,sys.argv[1:3]))
    for value in sys.argv[4:]:
        seed, arm = value.split("/")
        learn(home,int(seed),arm,sys.argv[3])
        gc.collect()
        torch.cuda.empty_cache()
