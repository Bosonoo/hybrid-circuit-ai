"""Independent FIXWIRE verification. Labelled trials and forward differences.

This module does not import the column generator, the order optimizer or
their mathematical helpers. The public CSVs are untrusted assertions.
"""
from collections import Counter
from functools import lru_cache
from itertools import combinations, permutations, product
from math import perm, factorial, comb
from pathlib import Path
import argparse
import csv
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pairwire import table,BASE


def read(name):
    with (BASE/("pairwire_fix_"+name+"_001.csv")).open(encoding="ascii") as f:
        return list(csv.DictReader(f))


def enumeration(t,n,rev=False):
    pairs=list(combinations(range(n),2))
    if rev:pairs.reverse()
    cols=Counter()
    for slots in product(pairs,repeat=t):
        seen=[""]*n
        values=list(range(n))
        goals=[]
        for a,b in slots:
            values[b],values[a]=values[a],values[b]
            seen=[str(int(i in (a,b)))+s for i,s in enumerate(seen)]
            y=values.index(0)
            goals.append(int(seen[y],2) if y else 0)
        masks=tuple(int(s,2) for s in seen)
        cols[masks[0],tuple(sorted(v for v in masks[1:] if v)),tuple(goals)]+=1
    return cols


def normalized(t,rev):
    # At seven sites every nonopening record pattern is represented.
    full=enumeration(t,7,rev)
    verify={}
    for (a,b,g),cnt in full.items():
        w,left=divmod(cnt*(2**t),perm(6,len(b)))
        assert not left
        verify[a,b]=(g,w)
    assert len(verify)==len(full)
    for n in range(2,9):
        cards=enumeration(t,n,rev)
        for (a,b),(g,w) in verify.items():
            assert cards[a,b,g]*(2**t)==w*perm(n-1,len(b))
        assert sum(cards.values())==comb(n,2)**t
    file=[r for r in read("types") if int(r["t"])==t]
    assert len(file)==len(verify)
    for i,((a,b),(g,w)) in enumerate(sorted(verify.items())):
        row=file[i]
        assert (i,a,b,g,w)==(int(row["j"]),int(row["start"]),tuple(map(int,row["others"])),
                            tuple(map(int,row["path"])),int(row["w"]))
    return sorted((a,b,g,w) for (a,b),(g,w) in verify.items())


def coefficients(d):
    return tuple(int(d["d"+str(k)]) for k in range(7))


@lru_cache(32768)
def newton(d):
    vals=[sum(perm(n-1,l)*x for l,x in enumerate(d)) for n in range(8,15)]
    answer=[]
    while vals:
        answer.append(vals[0])
        vals=[b-a for a,b in zip(vals,vals[1:])]
    return tuple(answer)


def compare(a,b):
    return all(v>=u for v,u in zip(newton(a),newton(b),strict=True))


def winner(order,a,b,g,cuts):
    # Explicit head-to-head scores. Only nonopening sites present in
    # this case enter the maximum. A tie can never get a win.
    scores=[1+2*int(cuts[a])]+[2+2*order.index(str(j)) for j in b]
    top=max(scores)
    if scores.count(top)!=1:return False
    ix=scores.index(top)
    return (0 if not ix else b[ix-1])==g[-1]


def groups(two):
    cards={}
    maxima={}
    for row in read("two"):
        name=row["key"]
        cuts="300"+name[-1]
        bits=tuple(int(winner(name[:3],a,b,g,cuts))for a,b,g,w in two)
        assert "".join(map(str,bits))==row["mask"]
        assert all(sum(w for (a,b,g,w),z in zip(two,bits,strict=True) if z and len(b)==l)
                   ==int(row["d"+str(l)])for l in range(5))
        assert name not in cards
        cards[name]=bits
        if int(row["maximal"]):
            maxima[name]=bits
    assert set(cards)=={"".join(x)+str(k)for x in permutations("123") for k in range(4)}
    for bits in cards.values():
        assert any(all(a<=b for a,b in zip(bits,rep,strict=True)) for rep in maxima.values())
    assert len(maxima)==4
    return maxima


def accepted(key,a,b,g):
    if key=="end":return True
    x=a%4
    y=[j%4 for j in b if j%4]
    return winner(key[:3],x,y,g[:2],"300"+key[-1])


def audit_order(row,cases):
    order=row["order"]
    cuts=row["cuts"]
    assert len(cuts)==8 and all(x in "01234567" for x in cuts)
    totals=[0]*7
    for a,block in enumerate(cases):
        # Each column group can independently select any of the 8 cutoffs.
        choices=[[0]*7 for _ in range(8)]
        for b,g,w in block:
            points=[2+2*order.index(str(t)) for t in b]
            best=max(points)
            own=int(cuts[a])
            if not g[-1]:
                places=range(best//2,8)
            elif points.count(best)==1 and b[points.index(best)]==g[-1]:
                places=range(best//2)
            else:
                places=range(0)
            for j in places:choices[j][len(b)]+=w
            assert (own in places)==winner(order,a,b,g,cuts)
        assert all(compare(tuple(choices[int(cuts[a])]),tuple(q)) for q in choices)
        totals=[x+y for x,y in zip(totals,choices[int(cuts[a])],strict=True)]
    assert coefficients(row)==tuple(totals)
    return tuple(totals)


def check(back):
    started=time.monotonic()
    one,two,three=[normalized(t,back) for t in (1,2,3)]
    maxima=groups(two)
    known=read("best")
    assert len(known)==5 and {v["prefix"] for v in known}=={"end",*maxima}
    report=[]
    for rep in sorted(known,key=lambda v:v["prefix"],reverse=back):
        name=rep["prefix"]
        sample=[[]for _ in range(8)]
        for a,b,g,w in three:
            if accepted(name,a,b,g):sample[a].append((b,g,w))
        rows=read("three_"+name)
        assert [r["order"] for r in rows]==["".join(v) for v in permutations("1234567")]
        data=Counter()
        for row in (rows[::-1] if back else rows):
            ans=audit_order(row,sample)
            assert compare(coefficients(rep),ans)
            data[ans]+=1
        assert any(all(row[k]==rep[k] for k in row) for row in rows)
        assert len(data)==int(rep["profiles"]) and data[coefficients(rep)]==int(rep["orders"])
        report.append((name,len(data)))
    print("77 classes. All orders, cuts, differences and maxima verified",sorted(report),
          round(time.monotonic()-started,3),flush=True)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Use assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reverse",action="store_true")
    check(p.parse_args().reverse)
