"""RULEPATCHR. Fixed exception sets and exact extrema by forced-edge search.

The proof is conditional on the public decisions of the two-pass examiner.
No checkpoints, numerical packages or model output samples are needed.
"""
from collections import defaultdict
from itertools import product
from pathlib import Path
import argparse
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rulepatchr_cases as c
import rulepatchr_train as training
from exception_sources import Audit
import factortable_layout as io

PREFIX = "rulepatchr_"


def control_set():
    out = tuple(k for name in c.principal_masks() for k in (name, name + "_reverse"))
    assert len(out) == len(set(out)) == 18
    return out


def ticks(elapsed, write):
    if not __debug__ or not (0 <= elapsed < 7200):
        raise RuntimeError("invalid clock or -O")
    start = time.monotonic()

    def tick():
        t = time.monotonic() - start
        if t + elapsed >= 7200:
            raise RuntimeError("replication measurement limit")
        if write and shutil.disk_usage(HERE).free <= 17 * 2**30:
            raise RuntimeError("17 GiB free space safeguard")
        return t

    return tick


def read(s):
    return io.load(PREFIX + s)


def raw():
    """Reconcile the finite alphabets, signs, masks, assignments and indicators."""
    training.freeze()
    last, initial = {}, {}
    tickets = list(read("tickets"))
    assert len(tickets) == 36*len(c.SAVES)
    stacks = defaultdict(list)
    for row in tickets:
        key = (int(row["table"]), int(row["seed"]), row["arm"])
        stacks[key].append(row)
    assert set(stacks) == set(c.order())
    for job, series in stacks.items():
        assert tuple(int(r["step"]) for r in series) == c.SAVES
        assert len({r["cfg"] for r in series}) == 1
        assert [int(r["step"]) for r in series if r["resume"] != "na"] == [2000]
        assert series[0]["model"] == initial.setdefault(job[1], series[0]["model"])
        last[job] = series[-1]["model"]
    assert len(set(initial.values())) == len(c.STARTS)
    curves = defaultdict(list)
    for row in read("curves"):
        job = (int(row["table"]), int(row["seed"]), row["arm"])
        curves[job].append(row)
    assert set(curves) == set(last)
    assert all([int(r["step"]) for r in z] == list(range(0, 8001, 25))
               for z in curves.values())
    masks = c.principal_masks()
    def key(row):
        assert row["step"] == "8000"
        return (int(row["table"]), int(row["seed"]), row["arm"], row["split"])
    chunks = defaultdict(list)
    for row in read("letters"):
        parts = chunks[key(row)]
        assert int(row["stripe"]) == len(parts)
        parts.append(row["choices"])
    known = {}
    hidden, decisions, intact = {}, {}, {}
    for r in read("runs"):
        k = key(r)
        job, name = k[:3], k[-1]
        assert k not in known and r["mask"] == masks[name] and r["model"] == last[job]
        assert r["hidden"] == hidden.setdefault(job, r["hidden"])
        assert c.signature(chunks[k]) == r["digest"]
        ans = [io.decode(r[f], n) for f, n in
               zip(("practice", "monitor", "reserved"), (300,115,114), strict=True)]
        targets = c.decks(job[0], job[2], True)
        for i, name0 in enumerate(("practice", "monitor")):
            count = sum(a == b[2] for a,b in zip(ans[i], targets[i], strict=True))
            assert count == int(curves[job][-1][name0])
        assert intact.setdefault(job, sum(ans, [])) == sum(ans, [])
        values = io.unpacked(chunks[k], 115**2)
        assert values[::116] == ans[1]
        assert all(0 <= v <= 23 for v in values)
        decisions[k] = values
        decisions[job+(name+"_reverse",)] = [values[j*115+i] for i in range(115)
                                               for j in range(115)]
        known[k] = True
    assert set(known) == set(chunks) == {(*j, m) for j in last for m in masks}
    assert set(decisions) == {(*j, m) for j in last for m in control_set()}
    return intact, decisions


def exchange(g, given, reverse=False):
    """Return F, W, B, and per-target flags on the set of extendable pairs.

    given is a list of lists of (pair, hit), restricted to extendable pairs.
    Every perfect matching hits exactly one such pair per target.
    """
    fixed, reachable = [], []
    good, bad = [], []
    for options in given:
        assert options
        yes = [a for a, hit in options if hit]
        no = [a for a, hit in options if not hit]
        fixed.append(int(not no))
        reachable.append(int(bool(yes)))
        # Constant contributions cannot affect the optimizing assignment.
        if yes and no:
            good.append(yes)
            bad.append(no)
    if reverse:
        good.reverse()
        bad.reverse()
    best, upper, _ = g.optimum(good)
    loss, lower, _ = g.optimum(bad)
    best += sum(fixed)
    worst = sum(reachable) - loss
    for goal, witness in ((worst,lower), (best,upper)):
        assert len(witness) == g.n
        assert all(len({g.edges[e][j] for e in witness}) == g.n for j in (0,1))
        realized = []
        for options in given:
            bit, = (int(ok) for pair, ok in options if pair <= witness)
            realized.append(bit)
        assert sum(realized) == goal
    assert sum(fixed) <= worst <= best <= sum(reachable)
    return sum(fixed), worst, best, fixed, reachable


def tests(edge_set, supports, y, values, reverse):
    """Compare paired and copy-discounted success on the same cells and states."""
    g = edge_set
    options, clean = [], []
    stats = []
    for j, (goals, choices) in enumerate(zip(y, supports, strict=True)):
        joint = []
        strict = []
        copies = 0
        for pos, pair in choices:
            correct = all(x[pos] == t for x,t in zip(values,goals,strict=True))
            copy = any(x[(g.k + 1)*e] == t for x,t in zip(values,goals,strict=True)
                       for e in pair)
            copies += copy
            joint.append((pair, correct))
            strict.append((pair, correct and not copy))
        options.append(joint)
        clean.append(strict)
        stats.append(dict(support=len(choices), copied=copies,
                          paired=sum(q for _,q in joint), strict=sum(q for _,q in strict)))
    f,w,b,flags,possible = exchange(g,options,reverse)
    fs,ws,bs,protected,scorable = exchange(g,clean,reverse)
    assert fs<=f and ws<=w and bs<=b
    for i, r in enumerate(stats):
        r.update(always=flags[i],possible=possible[i],always_clean=protected[i],
                 possible_clean=scorable[i])
        assert 0 <= r["strict"] <= min(r["paired"],r["support"]-r["copied"])
    modes = dict(F=f, W=w, B=b, Fs=fs, Ws=ws, Bs=bs,
                 ever=sum(possible), ever_clean=sum(scorable),
                 never_copy=sum(z["copied"] == 0 for z in stats),
                 sometimes_copy=sum(0 < z["copied"] < z["support"] for z in stats),
                 always_copy=sum(z["support"] == z["copied"] for z in stats))
    return modes,stats


def select_sources(g, cells):
    x = [[(j, a) for j,a,valid in g.support(cell[:2]) if valid] for cell in cells]
    assert all(x)
    return x


def analyze(inits, decisions, tick, reverse=False):
    bins, cases = {}, {}
    ordered = lambda seq: sorted(seq, reverse=reverse)
    for t in ordered(c.TABLES):
        full = c.full(t)
        idx,left,right,_ = c.assignment(t)
        g = Audit(23, [q[:2] for q in full[300:415]], reverse)
        supports = select_sources(g,[full[j] for j in idx])
        held = select_sources(g,full[415:])
        targets = list(zip(left,right,strict=True))
        for seed,decay,mask in ordered(product(c.STARTS, (0,1), control_set())):
            tick()
            jobs = [(t,seed,a if decay else a+"0") for a in ("left","right")]
            ordinary = [inits[j] for j in jobs]
            both = [decisions[(*j,mask)] for j in jobs]
            def simple(i, z):
                return all(row[i] == target for row,target in zip(ordinary,z,strict=True))
            common = sum(simple(i,(full[i][2],)*2) for i in range(300) if i not in idx)
            x = sum(simple(i,q) for i,q in zip(idx,targets,strict=True))
            y = sum(simple(i,(full[i][2],)*2) for i in range(415,529))
            upper = sum(any(both[0][p]==both[1][p]==v[2] for p,_ in supp)
                        for supp,v in zip(held,full[415:],strict=True))
            counts = {}
            for role,a,assigned in zip(("left","right"),ordinary,(left,right),strict=True):
                counts[role+"_same"] = sum(a[i]==full[i][2] for i in range(300) if i not in idx)
                counts[role+"_x"] = sum(a[i]==q for i,q in zip(idx,assigned,strict=True))
                counts[role+"_y"] = sum(a[i]==full[i][2] for i in range(415,529))
            outcome, per = tests(g,supports,targets,both,reverse)
            meta = dict(table=t, seed=seed, decay=decay, split=mask)
            key = t,seed,decay,mask
            bins[key] = dict(**meta, **counts, common=common, X0=x, Y0=y, upper_y=upper,
                             **outcome)
            for j, detail, a, b in zip(idx,per,left,right,strict=True):
                i,h,r = full[j]
                cases[key+(j,)] = dict(**meta, cell=j, row=i, col=h, rule=r, left=a,
                                      right=b, **detail)
    assert len(bins)==324 and len(cases)==324*23
    return [bins[k] for k in sorted(bins)], [cases[k] for k in sorted(cases)]

def comparisons(scores):
    rows=[]
    for t,seed in product(c.TABLES,c.STARTS):
        data={(r["decay"],r["split"]):r for r in scores
              if (r["table"],r["seed"])==(t,seed)}
        assert len(data)==36
        practiced=int(all(z["common"]+z["X0"]==300 for z in data.values()))
        main=data.pop((1,"physical"))
        fixed = [(1,"random"),(0,"physical"),(0,"random")]
        competitors = [k for k in data if k[0] and k[1].split("_")[0]!="physical"]
        assert len(competitors)==16
        best=max(r["B"] for r in data.values())
        strict=max(r["Bs"] for r in data.values())
        scores0 = [z["B"] for z in data.values()]
        rows.append(dict(table=t, seed=seed, practice=practiced, F=main["F"], W=main["W"],
                         B=main["B"], best=best, best_ties=scores0.count(best),
                         D=main["F"]-best, primary=int(practiced and main["F"]>best),
                         Fs=main["Fs"], Ws=main["Ws"], Bs=main["Bs"], best_strict=strict,
                         Ds=main["Fs"]-strict, Hs=main["Ws"]-strict,
                         original=max(data[k]["B"] for k in fixed),
                         reverse=data[1,"physical_reverse"]["B"],
                         random=max(data[k]["B"] for k in competitors),
                         zero=data[0,"physical"]["B"], X0=main["X0"],
                         Y0=main["Y0"], upper_y=main["upper_y"],
                         never_copy=main["never_copy"], sometimes_copy=main["sometimes_copy"],
                         always_copy=main["always_copy"], ever_clean=main["ever_clean"]))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reverse",action="store_true")
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--elapsed",type=float,default=0.)
    args=parser.parse_args()
    tick=ticks(args.elapsed,args.write)
    assert not (args.reverse and args.write)
    data, instances=analyze(*raw(), tick, args.reverse)
    rows=comparisons(data)
    for label, z in (("bounds", data),("cases",instances),("gates",rows)):
        tick()
        io.save(PREFIX + label,z,args.write,per=3500)
    for r in rows:
        print(*(r[k] for k in ("table","seed","F","best","D","Ds","Hs","upper_y")))
    print("Practice groups passed",sum(r["practice"] for r in rows))
    print("Primary groups passed",sum(r["primary"] for r in rows))
    print("Global difference",min(r["F"] for r in rows)-max(r["best"] for r in rows))
    print("Elapsed",tick())


if __name__=="__main__":
    main()
