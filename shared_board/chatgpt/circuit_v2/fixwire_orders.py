"""FIXWIRE. All rank orders with simultaneous nonnegative polynomial checks.

Each row of the certificate gives a priority order and a witnessing cutoff
for each of the eight opening histories, plus all scaled coefficients.
The worst optimum gap shown for each k includes the winning order.
"""
import argparse
from collections import Counter
from functools import lru_cache
from itertools import permutations
from pathlib import Path
from time import monotonic
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import fixwire as f

BASE=8
KEEP={
    "end":(0,8,76,112,62,14,1),
    "1323":(0,8,60,100,62,14,1),
    "2131":(0,0,44,104,62,14,1),
    "2133":(0,8,44,84,58,14,1),
    "3212":(0,8,60,100,62,14,1),
}


@lru_cache(None)
def convert(val):
    return f.change(val,BASE)


def dominate(x,y):
    return all(a>=b for a,b in zip(convert(x),convert(y),strict=True))


@lru_cache(40000)
def select(code):
    # Each tuple encodes (minimum cut at which outcome changes, weight
    # gained or lost at the change, factorial degree). Build all 8 cuts.
    vec=[0]*7
    delta=[[0]*7 for _ in range(8)]
    for h,w,l in code:
        if w<0:vec[l]-=w
        delta[h][l]+=w
    vals=[]
    for d in delta:
        vec=tuple(v+t for v,t in zip(vec,d,strict=True))
        vals.append(vec)
    val,e=max((v[::-1],i) for i,v in enumerate(vals))
    x=val[::-1]
    assert all(d==x or dominate(x,d) for d in vals)
    return x,e


def solve(rows,code,mask):
    bins=[[]for _ in range(8)]
    for item,(h,sign),take in zip(rows,code,mask,strict=True):
        if sign and take:
            bins[item.a].append((h,item.w*sign,len(item.b)))
    winners=[select(tuple(b)) for b in bins]
    e=tuple(s for x,s in winners)
    totals=tuple(map(sum,zip(*(x for x,s in winners),strict=True)))
    assert f.collected(rows,tuple(bool(ok and f.correct(g,e[row.a]))
                       for row,g,ok in zip(rows,code,mask,strict=True)))==totals
    return totals,e


def certify(reverse):
    data=f.paths(3)
    masks={"end":(1,)*len(data)}
    masks.update({k:f.extend(m) for k,m in f.prefix().items()})
    assert set(masks)==set(KEEP)
    proof={k:[] for k in masks}
    for perm in sorted(permutations(range(1,8)),reverse=reverse):
        r=f.rank(perm)
        code=tuple(f.goal(x,r) for x in data)
        for name in sorted(masks,reverse=reverse):
            pick,cuts=solve(data,code,masks[name])
            assert dominate(KEEP[name],pick)
            proof[name].append(dict(order=f.slug(perm),cuts=f.slug(cuts),
                               **{"d"+str(j):w for j,w in enumerate(pick)}))
    return proof


def summary(k,lst):
    total=Counter(tuple(t["d"+str(j)] for j in range(7)) for t in lst)
    winning=KEEP[k]
    assert winning in total and len(lst)==5040
    row=next(t for t in lst if tuple(t["d"+str(j)] for j in range(7))==winning)
    return dict(prefix=k,profiles=len(total),orders=total[winning],**row)


def main(argv):
    started=monotonic()
    data=certify(argv.reverse)
    f.table("fix_types",f.lists(argv.reverse),argv.write)
    f.table("fix_two",f.pref_table(),argv.write)
    totals=[]
    for key in sorted(data):
        rows=sorted(data[key],key=lambda t:t["order"])
        totals.append(summary(key,rows))
        print(totals[-1])
        f.table("fix_three_"+key,rows,argv.write)
    f.table("fix_best",totals,argv.write)
    print("25200 orders checked",round(monotonic()-started,3),flush=True)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions")
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--write",action="store_true")
    cmd.add_argument("--reverse",action="store_true")
    main(cmd.parse_args())
