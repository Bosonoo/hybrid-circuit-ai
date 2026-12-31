"""BICOLOR. Test first on the released decisions, then in reverse.

No training. A forced matching calculation and an exhaustive assignment pass
agree on every usable pair, including all 277 nonexceptional practice cells.
"""
from collections import Counter
from itertools import product
from pathlib import Path
import argparse
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exception_sources import Audit
import bicolor as geo
import factortable_layout as io
import rulepatchr_cases as c
import rulepatchr_scores as sc
import transversal_cover as exhaustive


def supports(n, edges, coords, reverse=False, tick=lambda: None):
    """Both methods. Retain indices into the oriented decision strings."""
    h = Audit(n,edges,reverse)
    d = len(edges)
    positions = []
    for xy in coords:
        pos = sorted(j for j, _, ok in h.support(xy) if ok)
        assert pos
        positions.append(pos)
    tick()
    total = 0
    mass = Counter()
    for m,used in exhaustive.blocks(n,edges,reverse,2**17 if reverse else 2**18):
        total += m
        tick()
        for i,u in enumerate(used):
            if u:
                for j,v in enumerate(used):
                    if v:
                        mass[d*i+j] += (u&v).bit_count()
    assert total>0 and sum(mass.values()) == n*n*total
    counts = [[] for _ in range(n*n)]
    for pos, num in mass.items():
        e,f = divmod(pos,d)
        if num:
            counts[edges[e][0]*n+edges[f][1]].append((pos,num))
    for a in counts:
        assert sum(num for pos,num in a) == total
    for xy, chosen in zip(coords,positions,strict=True):
        assert sorted(k for k,w in counts[xy[0]*n+xy[1]]) == chosen
    return positions,total


def stable(values, supports, goal, reverse=False):
    """One version and one mask. Ties have value 23 and count as failures."""
    assert len(goal)==len(supports) and all(supports)
    return {k for k,(v,pairs) in enumerate(zip(goal,supports,strict=True))
            if all(values[j]==v for j in (reversed(pairs) if reverse else pairs))}


def classify(assignment,sets,paths,clean,cells,reverse=False):
    idx,left,right,_=assignment
    fixed=set(idx) & sets["left"] & sets["right"]
    distinct = {}
    counts = {}
    rows = {}
    for side, labels in (("left",left),("right",right)):
        available = set()
        proved = set()
        lengths = []
        kept = clean & sets[side]
        for (role,i,b),(a,path) in sorted(paths.items(),reverse=reverse):
            if role != side:
                continue
            assert i in idx and path[0] == i and a==labels[idx.index(i)]
            available.add(i)
            hits=sum(q in kept for q in path[1:])
            ok=i in fixed and hits==len(path)-1
            if ok:
                geo.certify(cells,kept,a,b,path)
                proved.add(i)
                lengths.append(len(path))
            rows[side,i,b] = dict(role=side,cell=i,rival=b,label=a,
                                  length=len(path),indices="i"+"-".join(map(str,path)),
                                  fixed=int(i in fixed),others=hits,ok=int(ok))
        # Check independently by traversing only universally correct clean cells.
        for i,a in zip(idx,labels,strict=True):
            recovered = geo.search(cells, kept, i, a, reverse) if i in fixed else {}
            expected = {b:paths[k,i,b][1] for (k,j,b),row in rows.items()
                        if k==side and i==j and row["ok"]}
            assert recovered == expected
        distinct[side] = proved
        counts.update({side+"_geometry": len(available), side+"_clean": len(kept),
                       side+"_cycles": len(lengths), side+"_min": min(lengths,default=0)})
    l,r = distinct["left"],distinct["right"]
    summary = dict(F=len(fixed), L=len(l), R=len(r), union=len(l|r), both=len(l&r),
                   secondary=int(bool(l and r)), stronger=int(bool(l&r)),**counts)
    assert l|r <= fixed
    return summary, [rows[k] for k in sorted(rows)]


def measure(tick,reverse):
    _,mat = sc.raw()
    lookup = {(int(z["table"]),int(z["seed"]),int(z["decay"]),z["split"]):int(z["F"])
              for z in sc.read("bounds")}
    assert len(lookup)==324
    trials = geo.eligibility(reverse)
    summary, details = {}, {}
    for t in sorted(trials,reverse=reverse):
        full = c.full(t)
        idx,left,right,_=given=c.assignment(t)
        clean = set(range(300)) - set(idx)
        supp,total = supports(c.COUNT,[p[:2] for p in full[300:415]],
                              [p[:2] for p in full[:300]],reverse,tick)
        labels = {s:[v for _,_,v in c.decks(t,s)[0]] for s in ("left","right")}
        for seed,d,mask in sorted(product(c.STARTS,(0,1),sc.control_set()),reverse=reverse):
            tick()
            here = t,seed,d,mask
            meta = dict(table=t,seed=seed,decay=d,split=mask)
            fixed = {s:stable(mat[t,seed,s if d else s+"0",mask],supp,labels[s],reverse)
                     for s in labels}
            score, examples = classify(given,fixed,trials[t],clean,full,reverse)
            assert score["F"]==lookup[here]
            summary[here]=dict(**meta,matchings=total,**score)
            details[here] = [dict(**meta,**row) for row in examples]
    assert set(summary) == set(lookup)
    return ([summary[k] for k in sorted(summary)],
            [z for k in sorted(details) for z in details[k]])


def main():
    par=argparse.ArgumentParser(description=__doc__)
    par.add_argument("--reverse",action="store_true")
    par.add_argument("--elapsed",type=float,default=0.)
    par.add_argument("--write",action="store_true")
    args=par.parse_args()
    assert not(args.reverse and args.write) and 0<=args.elapsed<3600
    start=time.monotonic()
    check=sc.ticks(args.elapsed,args.write)
    def tick():
        if check()+args.elapsed>=3600:
            raise TimeoutError("one-hour limit")
    trials,details=measure(tick,args.reverse)
    assert sum(len(str(a)) for a in trials+details)<100*2**20
    for name,items in (("groups",trials),("witness",details)):
        tick()
        io.save("bicolor_"+name,items,args.write,per=2500)
    main_trials=[z for z in trials if z["decay"]==1 and z["split"]=="physical"]
    assert len(main_trials)==9
    for z in main_trials:
        print(*(z[k] for k in ("table","seed","F","L","R","union","both")))
    for k in ("secondary","stronger","union"):
        print(k,sum(bool(z[k])for z in main_trials))
    tick()
    print("Elapsed",time.monotonic()-start)


if __name__=="__main__":
    main()
