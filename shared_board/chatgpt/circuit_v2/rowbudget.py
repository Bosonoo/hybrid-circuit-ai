"""ROWBUDGET. An exact follow-up on the 1/5 versus 1/3 construction.

Input thresholds and the simple constructions were observed before this
diagnostic was written. No new training. All proof calculations are rational.
k and l refer to different constraint indices, perhaps at one letter site.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path
import argparse
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import budgetread as br
import sourcehull as sh
from sourcehull_study import read, unpack, csv_file, setup

Q = F(1,4)


def clean(a, b):
    """They never contain the same non-target symbol at a common site."""
    assert len(a) == len(b)
    return not any(u == v and u for u,v in zip(a,b))


def letters(old, new):
    columns, harms = sh.encode(old,new)
    # Reconstruct the name of each retained coordinate independently.
    names = {}
    for i in range(len(old[0])):
        for k in range(1,27):
            c = tuple(int(w[i]==0)-int(w[i]==k) for w in old)
            h = tuple(int(w[i]==k)-int(w[i]==0) for w in new)
            names.setdefault((c,h),(i,k))
    assert tuple(names) == tuple(zip(zip(*columns),zip(*harms)))
    return columns,harms,tuple(names.values())


def direct(old, new, coords):
    """Find the cheapest member of the stated *sufficient* family."""
    positive = {v for w in new for v in enumerate(w) if v[1]}
    # Identical combined old/incoming profiles are interchangeable even
    # when their slot numbers differ. Keep one representative per profile.
    positive.intersection_update(coords)
    possible = []
    for i,j in combinations(range(1,len(old)),2):
        c,d = old[i],old[j]
        if not all(clean(w,c) or clean(w,d) for w in new):
            continue
        # One observed coordinate with scores -1,0 and a second with 0,-1.
        left = [coords.index(a) for a in enumerate(c)
                if a in positive and d[a[0]] and d[a[0]] != a[1]]
        right = [coords.index(a) for a in enumerate(d)
                 if a in positive and c[a[0]] and c[a[0]] != a[1]]
        if left and right:
            possible.append((2 if clean(c,d) else 3,i,j,min(left),min(right)))
    return min(possible) if possible else None


def verify_simple(cols, harms, result):
    n,i,j,k,l = result
    assert k != l and i != j
    assert cols[0] == (1,)*len(cols[0])
    rows = [tuple(F(1+z,2) for z in cols[h]) for h in (i,j)]
    assert (rows[0][k],rows[0][l],rows[1][k],rows[1][l]) == (0,2*Q,2*Q,0)
    if n == 2:
        assert min((a+b)/2 for a,b in zip(*rows)) >= Q
    else:
        rows.append((Q,)*len(cols[0]))
    # Incoming counters are responses in the optimization dual only.
    for h in harms:
        assert any(all(2*x>=y for x,y in zip(row,h)) for row in rows)
    H = tuple(map(max,zip(*harms)))
    assert max(sh.price(rows,h)[0] for h in harms) == 2
    assert sh.price(rows,H)[0] == 4
    assert sh.price(rows,(1,)*len(H))[0] == 4


def intervals(before, group, i, j):
    """Intersect closed intervals with a union of vertex halfspaces."""
    left, right = [], []
    for d in group:
        slope = d[i]-d[j]
        if not slope:
            if d[j]<=Q:
                return before
        elif slope > 0:
            left.append((Q-d[j])/slope)
        else:
            right.append((Q-d[j])/slope)
    lo = max(left,default=F(-1))
    hi = min(right,default=F(2))
    if lo>=hi or lo>=1 or hi<=0:
        return before
    after = []
    for a,b in before:
        if a<=lo:
            after.append((a,min(lo,b)))
        if b>=hi:
            after.append((max(hi,a),b))
    return after


def forced(groups, i, j):
    """Find two unique old reads whose midpoint fails a third comparison."""
    singles = {}
    for z,group in enumerate(groups):
        value = min(d[i]+d[j] for d in group)
        if value != 2*Q:
            continue
        active = {d for d in group if d[i]+d[j]==value}
        if len(active)==1:
            d, = active
            singles.setdefault((d[i],d[j]),(z,d))
    a, left = singles[2*Q,0]
    b, right = singles[0,2*Q]
    failed = [(k,(x+y)/2) for k,(x,y) in enumerate(zip(left,right)) if (x+y)/2<Q]
    assert failed
    k,v = min(failed)
    return a,b,k,v


def obstruction(cols, harms, coords, reverse=False):
    """All possible two-coordinate witnesses for an extremal two-row bank."""
    groups = []
    for h in harms:
        vertices = br.capped(cols,h,2,reverse=reverse)
        points = {tuple(F(sh.dot(row,v[:-1]),2*v[-1]) for row in zip(*cols))
                  for v in vertices}
        assert all(all(2*z >= t for z,t in zip(d,h)) for d in points)
        groups.append(sorted(points))
    positive = [k for k,p in enumerate(zip(*harms)) if max(p)==1]
    assert all(any(h[i]==1 for h in harms) for i in positive)
    tested, rows = 0,[]
    for i,j in combinations(positive,2):
        tested += 1
        allowed = [(F(0),F(1))]
        for group in (groups[::-1] if reverse else groups):
            allowed = intervals(allowed,group,i,j)
            if not allowed:
                break
        if not allowed:
            continue
        # Do not silently discard an interval or a multi-point feasible set.
        if allowed != [(2*Q,2*Q)]:
            raise ArithmeticError("unresolved two-row multiplier")
        a,b,k,v = forced(groups,i,j)
        rows.append(dict(site_i=coords[i][0],letter_i=coords[i][1],
                         site_j=coords[j][0],letter_j=coords[j][1],
                         harm_i=a,harm_j=b,failed_site=coords[k][0],
                         failed_letter=coords[k][1],midpoint=str(v)))
    return tested,rows


def analyse(reverse=False):
    deck = read("sourcehull_inputs")
    prior = {(int(v["pair"]),int(v["role"])):v for v in read("budgetread_bounds")
             if v["mu"]=="1/4" and v["b"]=="2"}
    assert len(deck) == len(prior) == 144
    results, evidence = [],[]
    for r in (deck[::-1] if reverse else deck):
        pair, role = int(r["pair"]),int(r["role"])
        old,new = unpack(r["previous"]),unpack(r["current"])
        assert old[0] == (0,)*len(old[0]) and all(any(w) for w in new)
        cols,harms,coords = letters(old,new)
        # Automatic equality for maximal protection b=1 if ANY incoming
        # word admits only the all-target vertex in the truncated problem.
        unique = sum(sum(all(not x or not y for x,y in zip(v,w)) for v in old)==1
                     for w in new)
        assert unique
        result = direct(old,new,coords)
        base = prior.pop((pair,role))
        assert (result is not None) == (F(base["low"])==F(1,5))
        cases, survivors = 0, []
        if result:
            verify_simple(cols,harms,result)
            n,i,j,k,l = result
            s,u = coords[k]
            t,v = coords[l]
            if n==3:
                cases,survivors = obstruction(cols,harms,coords,reverse)
                for observed in survivors:
                    evidence.append(dict(pair=pair,role=role,**observed))
        else:
            if F(base["low"])<=F(1,5):
                raise ArithmeticError("uncertified exclusion")
            n,i,j,s,u,t,v = [-1]*7
        results.append(dict(pair=pair,role=role,harms=len(harms),only_target=unique,
            min_rows=n,old_left=i,old_right=j,site_k=s,rival_k=u,site_l=t,rival_l=v,
            supports=cases,survive=len(survivors)))
    assert not prior
    key = lambda r:(r["pair"],r["role"])
    return sorted(results,key=key),sorted(evidence,key=key)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write",action="store_true")
    p.add_argument("--reverse",action="store_true")
    args = p.parse_args()
    setup()
    start = time.monotonic()
    rows,proof = analyse(args.reverse)
    csv_file(rows,HERE/"metrics/rowbudget_counts_001.csv",args.write)
    csv_file(proof,HERE/"metrics/rowbudget_obstructions_001.csv",args.write)
    print(Counter(r["min_rows"] for r in rows),sum(r["supports"] for r in rows),
          len(proof),sum(r["only_target"] for r in rows),round(time.monotonic()-start,3))
