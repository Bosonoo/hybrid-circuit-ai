"""LABELDOOR | exact hindsight limits for discrete answers and donor identity.

Predictions come entirely from FACTORTABLE's public symbol files. Use
--reverse to visit matched rectangles in the opposite order. Ties have
their own natural outcome. A true label is never the tie class.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from hashlib import sha256
from math import lcm
from pathlib import Path
from statistics import median
import argparse
import shutil
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import factortable_cases as fc
import factortable_grade as fg
import factortable_layout as grid


def weights(target):
    """One unit per eligible destination, split equally over eligible pairs."""
    counts = Counter(target)
    if not counts:
        raise ValueError("empty destination set")
    scale = lcm(*set(counts.values()))
    w = {k:scale//v for k,v in counts.items()}
    mass = [w[k] for k in target]
    assert sum(mass) == len(w)*scale
    return len(w), mass, len(w)*scale


def ceilings(coarse, left, right, outcome, mass, total):
    """Keys are ordered. Left reveals A's ID, right B's. Both reveal both."""
    lookup = defaultdict(Counter)
    A, B = defaultdict(Counter), defaultdict(Counter)
    for z, a, b, c, w in zip(coarse,left,right,outcome,mass,strict=True):
        lookup[z][c] += w
        A[z,a][c] += w
        B[z,b][c] += w
    # Both finer keys determine z, included redundantly here for grouping.
    def better(grouped):
        by_pair = Counter()
        for (z, _), codes in grouped.items():
            by_pair[z] += max(codes.values())
        return by_pair
    ca, cb = better(A), better(B)
    assert set(ca) == set(cb) == set(lookup)
    both_outputs = sum(max(z.values()) for z in lookup.values())
    aid, bid = sum(ca.values()), sum(cb.values())
    picked = sum(max(ca[k],cb[k]) for k in lookup)
    assert 0 < both_outputs <= min(aid,bid) <= max(aid,bid) <= picked <= total
    return dict(zip(("answers","left","right","stronger","choose","ids"),
                    (F(n,total) for n in (both_outputs,aid,bid,max(aid,bid),picked,total))))


def twins(keys, truth, pred):
    """Unweighted counts. The earlier endpoints are counted once, never twice."""
    numbers, good = defaultdict(Counter), defaultdict(Counter)
    for z, c, p in zip(keys,truth,pred,strict=True):
        numbers[z][c] += 1
        if c == p:
            good[z][c] += 1
    def different(counts):
        n = sum(counts.values())
        return (n*n-sum(t*t for t in counts.values()))//2
    return sum(map(different,numbers.values())),sum(map(different,good.values()))


def score(l,r,target,labels,native,pred):
    """Ordinary lists of integer practice IDs and symbol outcomes."""
    z = list(zip(l,r,strict=True))
    assert len(set(z)) == len(l) == len(target) == len(pred)
    assert all(0 <= x < fc.COUNT for x in labels)
    assert all(0 <= x <= fc.COUNT for x in native)
    assert all(0 <= x <= fc.COUNT for x in pred)
    outputs = [(native[a],native[b]) for a,b in z]
    truth = [labels[q] for q in target]
    count, mass, total = weights(target)
    hits = sum(w for y,c,w in zip(pred,truth,mass) if y==c)
    correct = F(hits,total)
    best = ceilings(outputs,l,r,truth,mass,total)
    agree = ceilings(outputs,l,r,pred,mass,total)
    # Minimal disagreement dominates any surplus accuracy.
    assert all(correct-best[k] <= 1-agree[k] for k in best)
    assert best["ids"] == agree["ids"] == 1
    left, left_both = twins(((a,native[b]) for a,b in z),truth,pred)
    right, right_both = twins(((native[a],b) for a,b in z),truth,pred)
    assert 0 <= left_both <= left and 0 <= right_both <= right
    values = dict(correct=correct,**best,**{"match_"+k:v for k,v in agree.items()},
                  gain=correct-best["stronger"], adapt_gain=correct-best["choose"])
    nums = dict(retained=count, pairs=len(z), distinct=len(set(outputs)),
                a_twins=left,a_hits=left_both,b_twins=right,b_hits=right_both)
    # Store an exact digest in addition to the readable statistics.
    digest = sha256(repr((total,tuple(values.items()),tuple(nums.items()))).encode("ascii"))
    record = dict(**nums,**{k+"_ppm":fg.ppm(v) for k,v in values.items()},exact=digest.hexdigest())
    return record,values


def grades(reverse=False):
    start = time.monotonic()
    _, receipts = fg.trajectories()
    original = {fg.identifier(v): v for v in grid.load("panels")
                if v["panel"] == "all" and v["destination"] == "practised"}
    cache = {}
    details = []
    for uid, edges, truth, _, native, labels, _, b in fg.witnesses(receipts):
        if time.monotonic()-start > 1700:
            raise RuntimeError("time limit")
        table, seed, arm, step, kind = uid
        if step == 100:
            continue
        l,r,u,v = edges
        assert (u>=fg.M).all()
        master = original[uid]
        raw = v < fg.M
        clean = raw & (native[l]!=labels[v]) & (native[r]!=labels[v])
        for mode,ok in (("all",raw),("anti",clean)):
            L,R,T,P = [a[ok].tolist()[::(-1 if reverse else 1)] for a in (l,r,v,b)]
            report,frac = score(L,R,T,labels.tolist(),native.tolist(),P)
            old = {"all":("targets","pairs","taught_ppm"),
                   "anti":("retained","available","clean_ppm")}[mode]
            for key,source in zip(("retained","pairs","correct_ppm"),old):
                assert report[key] == int(master[source])
            row = dict(table=table,seed=seed,arm=arm,step=step,split=kind,subset=mode,**report)
            details.append(row)
            k = (*uid[:4],mode)
            # All splits have an identical set of admitted cases and labels.
            comps = tuple(frac[n] for n in ("answers","left","right","choose"))
            if kind == "physical":
                cache[k] = (report["retained"],frac["gain"],frac["adapt_gain"],comps)
            else:
                assert comps == cache[k][3]
    assert len(details) == 36*2*3*2
    results = []
    for arm in fc.ARMS:
        for table in fc.TABLES:
            for step in (8000,32000):
                coverage = []
                out = dict(table=table,arm=arm,step=step)
                for mode in ("all","anti"):
                    cases = [cache[table,seed,arm,step,mode] for seed in fc.STARTS]
                    n, gains, adaptive, _ = zip(*cases)
                    coverage.append(min(n))
                    diff = median(gains)
                    passed = diff>0 if mode=="all" else diff>=F(1,10)
                    out.update({mode+"_ppm":fg.ppm(diff),
                                mode+"_choose_ppm":fg.ppm(median(adaptive)),
                                mode+"_positive":sum(v>0 for v in gains),
                                mode+"_ok":int(passed)})
                ok = min(coverage)>=270 and out["all_ok"] and out["anti_ok"]
                results.append(dict(**out,worst=min(coverage),passed=int(ok)))
    return dict(labeldetail=details,labelgates=results)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--write",action="store_true")
    cmd.add_argument("--reverse",action="store_true")
    args = cmd.parse_args()
    if args.write:
        assert shutil.disk_usage(grid.FILES).free>17*2**30+100*2**20
    start = time.monotonic()
    data = grades(args.reverse)
    for label,rows in data.items():
        grid.save(label,rows,args.write)
    for result in data["labelgates"]:
        if result["arm"]=="permute":
            print(result)
    print("seconds",round(time.monotonic()-start,3),flush=True)
