"""MIDWIRE. Score fixed all-start gates on public decisions alone.

Includes a second implementation of both scoring oracles. No PyTorch needed.
"""
from collections import Counter
import argparse
import csv
import itertools
from pathlib import Path
import random
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pairwire import BASE, table

ABC="abcdefx"
ARMS=("slots","tied")
PLANS=tuple(itertools.product(range(101,113),ARMS))
TAPS=tuple(range(12))
WORD=19
M=4095


def records(name):
    with (BASE/f"pairwire_{name}_001.csv").open(encoding="ascii",newline="") as src:
        return list(csv.DictReader(src))


def collection(name,*keys):
    out={p:{} for p in PLANS}
    for r in records("mid_"+name):
        group=out[int(r["seed"]),r["arm"]]
        index=tuple(int(r[k]) for k in keys)
        assert index not in group
        group[index]=r
    assert all(out.values())
    return out


def act(p,a,b,real):
    return a+b-p if real and p in (a,b) else p


def truth():
    # The order of the 36 histories comes from the PAIRWIRE catalog. Rebuild
    # the label of each history and check its role isomorphism class.
    histories={}
    labels={}
    for r in records("history"):
        if (r["seed"],r["arm"],r["sites"])!=("1","slots","6"):
            continue
        j=int(r["case"])
        a,b,c,d,h,g=(int(r[k]) for k in ("a","b","c","d","real","second"))
        if j==WORD:
            assert (a,b,c,d,h,g)==(1,2,0,1,1,1)
        assert 0<=a<b<5 and 0<=c<d<5 and h in (0,1) and g in (0,1)
        p=act(0,a,b,h)
        q=act(p,c,d,g)
        assert (p,q)==(int(r["first"]),int(r["final"]))
        assert j not in histories
        histories[j]="a"+ABC[p]+ABC[q]
        label=(int(a==0),int(c==0),len({a,b}&{c,d}),h,g)
        assert label not in labels
        labels[label]=int(r["multiplicity"])
    assert set(histories)==set(range(36))
    pairs=list(itertools.combinations(range(6),2))
    reference=Counter((int(0 in u),int(0 in v),len(set(u)&set(v)),h,g)
                      for u,v in itertools.product(pairs,repeat=2)
                      for h,g in itertools.product(range(2),repeat=2))
    assert labels==reference
    return tuple(histories[j] for j in range(36))


def long_cases():
    # FLYSTITCH's panel consists of two 96-event histories for each of 128
    # orders. Twelve endpoints per unit. The final three events are selected
    # from the shuffled reserve of transpositions with one imagined event.
    pairs=list(itertools.combinations(range(6),2))
    held={(0,1),(2,4),(3,5)}
    blocks=[[],[]]
    for u,v in itertools.combinations(pairs,2):
        if len(set(u+v))!=3:
            continue
        k=int(u in held)+int(v in held)
        assert k<=1
        for other in pairs:
            if other in held or other in (u,v):
                continue
            for _ in range(3):
                blocks[k].append(((u,v),(v,u)))
    rand=random.Random(491033)
    for r in blocks:
        rand.shuffle(r)
    deck=blocks[1][576:704]
    prefix=random.Random(9181321)
    answers=[]
    for group in deck:
        data=[]
        for _ in range(93):
            u=pairs[prefix.randrange(15)]
            if prefix.randrange(3)!=0:
                data.append(u)
        def result(s,p):
            for a,b in data+list(s):
                p=act(p,a,b,1)
            return ABC[p]
        row="".join(result(s,p) for s in group for p in range(6))
        assert sum(x!=y for x,y in zip(row[:6],row[6:]))==3
        answers.append(row)
    assert len(answers)==128
    return answers


def grade_long(data,answers):
    ok=0
    joint=0
    unbroken=0
    assert len(data)==128
    for j,y in enumerate(answers):
        r=data[j,]
        q=r["picked"]
        assert r["truth"]==y and len(q)==12 and set(q)<=set(ABC)
        count=sum(a==b for a,b in zip(q,y))
        assert 0<=int(r["unbroken"])<=count
        ok+=count
        joint+=int(q==y)
        unbroken+=int(r["unbroken"])
    return dict(correct=ok,complete=joint,continual=unbroken)


def decode(r):
    parts=tuple(r[c] for c in ("open","first","second"))
    assert all(len(s)==36 and set(s)<=set(ABC) for s in parts)
    return tuple("".join(x) for x in zip(*parts))


def errors(x,y):
    assert len(x)==len(y)==36
    return {j for j in range(36) if x[j]!=y[j]}


def first_bad(scan,y):
    return next((n for n in range(7,25) if scan[n]!=y),0)


def score(scan,masks,y,n,t):
    base=scan[n]
    alone=masks[n,1<<t]
    inverse=masks[n,M^(1<<t)]
    old=errors(base,y)
    new=errors(alone,y)
    back=errors(inverse,y)
    start=errors(scan[6],y)
    eligible=not start
    only=old=={WORD} and base[WORD]=="aac"
    restored=not new
    spoiled=WORD in back
    passes=eligible and only and restored and spoiled
    lax=(WORD not in start and base[WORD] in ("aac","axc")
         and WORD not in new)
    return dict(n=n,tick=t,initial=len(start),errors=len(old),path=base[WORD],
                after=alone[WORD],back=inverse[WORD],
                sole=int(only),good=int(eligible and only),
                repaired=len(old-new),spoiled=len(new-old),
                none=int(restored),swap_errors=len(back),reverse=int(spoiled),
                extra=len(back-start),rescued=len(start-back),
                through=int(eligible and only and restored),event=int(passes),
                weak=int(lax),clean=int(lax and not new-old))


def check_anchors(scan,masks):
    for (n,k),picks in masks.items():
        for j in (0,1):
            start=(1<<(4*(j+1)))-1
            if k&start in (0,start):
                relevant=scan[6 if k&start else n]
                assert all(p[j]==q[j] for p,q in zip(picks,relevant))


def gate(counts):
    best=max(counts[j] for j in TAPS if j!=5)
    return int(counts[5]>=6 and counts[5]-best>=3),best


def check(write):
    y=truth()
    targets=long_cases()
    fit=collection("fits")
    trace=collection("receipts")
    long=collection("panel","j")
    base=collection("ordinary","n","mask")
    act=collection("intervention","n","mask")
    expected={k for t in TAPS for k in (1<<t,M^(1<<t))}
    out=[]
    debug=[]
    for i,a in PLANS:
        key=i,a
        tag=dict(seed=i,arm=a)
        r,=fit[key].values()
        h,=trace[key].values()
        assert (int(r["steps"]),int(r["repeated"]))==(512,10)
        assert int(r["total"])==(211 if a=="slots" else 217)
        assert r["course"]==fit[i,"tied"][()]["course"]
        for src,fields in [(r,"initial final course saves continued trace"),
                           (h,"tape choices evidence target")]:
            for k in fields.split():
                assert re.fullmatch("[0-9a-f]{64}",src[k])
        z=grade_long(long[key],targets)
        assert set(base[key])=={(n,0) for n in range(6,25)}
        scan={n:decode(row) for (n,_),row in base[key].items()}
        n=first_bad(scan,y)
        assert n==int(h["nstar"]) and 0<=int(h["delta32"])<=108
        assert set(act[key])==set(itertools.product({n,12}-{0},expected))
        masks={x:decode(row) for x,row in act[key].items()}
        check_anchors(scan,masks)
        for j in sorted({n,12}-{0}):
            for t in TAPS:
                debug.append(dict(**tag,first=int(j==n),fixed=int(j==12),
                                  **score(scan,masks,y,j,t)))
        f=score(scan,masks,y,12,5)
        main=[score(scan,masks,y,n,t) for t in TAPS] if n else []
        m=main[5] if n else {}
        out.append(dict(**tag,**z,delta32=h["delta32"],errors6=len(errors(scan[6],y)),
                        nstar=n,sole=m.get("sole",0),good=m.get("good",0),
                        through=m.get("through",0),reverse=m.get("reverse",0),
                        event=m.get("event",0),
                        ticks=sum(row["event"]<<row["tick"] for row in main),
                        weak=f["weak"],clean=f["clean"],bad12=f["errors"],
                        path12=f["path"],after12=f["after"],repairs12=f["repaired"],
                        losses12=f["spoiled"]))
    assert len(set(r[()]["course"] for r in fit.values()))==12
    for k in ("initial","final","trace"):
        assert len(set(r[()][k] for r in fit.values()))==24
    for k in ("target","evidence"):
        assert len(set(r[()][k] for r in trace.values()))==1
    totals=[]
    for arm in ARMS:
        rows=[r for r in out if r["arm"]==arm]
        assert len(rows)==12
        counts=[sum((r["ticks"]>>j)&1 for r in rows) for j in TAPS]
        result,rival=gate(counts)
        assert counts[5]==sum(r["event"] for r in rows)
        print(arm,counts,"passes",result)
        for j in TAPS:
            complete=[r for r in rows if r["complete"]==128]
            c=[r for r in debug if r["tick"]==j and r["arm"]==arm]
            chosen=[r for r in c if r["first"]]
            fixed=[r for r in c if r["fixed"]]
            assert len(fixed)==12
            assert counts[j]==sum(r["event"] for r in chosen)
            totals.append(dict(arm=arm,tick=j,denominator=12,
                               six=sum(r["errors6"]==0 for r in rows),
                               found=len(chosen),sole=sum(r["sole"] for r in chosen),
                               good=sum(r["good"] for r in chosen),
                               through=sum(r["through"] for r in chosen),
                               event=counts[j],perfect96=len(complete),
                               filtered=sum((r["ticks"]>>j)&1 for r in complete),
                               weak=sum(r["weak"] for r in fixed),
                               clean=sum(r["clean"] for r in fixed),
                               best_other=rival,passes=result))
    table("mid_effects",debug,write)
    table("mid_students",out,write)
    table("mid_timing",totals,write)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write",action="store_true")
    check(p.parse_args().write)
