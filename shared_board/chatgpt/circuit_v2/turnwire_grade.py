"""TURNWIRE. Select all contrary preferences, check coverage and exact counts."""
import argparse
from decimal import Decimal as D
from fractions import Fraction as F
from pathlib import Path
import csv
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pairwire import BASE,table
import pinwire_grade as grade


def read(name):
    with (BASE/f"pairwire_{name}_001.csv").open(encoding="ascii") as f:
        return list(csv.DictReader(f))


def inputs():
    boxes=grade.index(read("fade_rep"),"seed arm r cold")
    cuts=grade.index(read("pin_rep_contrast"),"seed arm r k")
    result={}
    for r in (1,2,3,4):
        snaps=grade.index([v for v in read("pin_rep_finite_"+str(r))
                          if int(v["n"])==1536],"seed arm j")
        for a in ("slots","tied"):
            for i in range(101,113):
                gaps=[F(snaps[i,a,j]["reference"])*(-1)**j.bit_count() for j in range(1<<r)]
                assert min(map(abs,gaps))>F(1,10**6)
                assert max(gaps)*min(gaps)>0
                u=cuts[i,a,r,-1]
                meta=boxes[i,a,r,0]
                e=int(meta["exponent"])
                assert (int(u["sign"])==int(meta["sign"])!=0 and e>=4)
                sign=int(u["sign"])
                if sign*gaps[0]<0:
                    assert (i,a) not in result
                    result[i,a]=r,e,sign
    assert set(result)=={(104,"slots"),(110,"tied")}
    return result


def states(low,high):
    S=2**160
    assert low<=high
    if low*10**6>S:return "p"
    if high*10**6< -S:return "m"
    if low==high==0:return "z"
    if 0<low and high*10**6<=S:return "a"
    if high<0 and low*10**6>=-S:return "b"
    return "u"


def codes(x):
    if x==0:return "z"
    if x>D("1e-6"):return "p"
    if x<D("-1e-6"):return "m"
    return "a" if x>0 else "b"


def uncover(seed,arm,r,e,side,leaves,probes,account):
    prefix=dict(seed=seed,arm=arm,r=r)
    points={1536,1<<e}
    intervals={}
    nex=1<<e
    unknown=0
    sampled={1536,nex}
    for j in range(1<<r):
        key=(seed,arm,r,j)
        meta=probes[key]
        rows=[v for k,v in leaves.items() if k[:4]==key]
        rows.sort(key=lambda x:int(x["a"]))
        assert rows
        p=1536
        z=[]
        for row in rows:
            a,b,low,high=(int(row[f]) for f in ("a","b","low","high"))
            assert a==p<=b
            p=b+1
            flag=states(low,high)
            assert flag==row["kind"]
            if z and flag!=z[-1][2]:
                sampled.update([a-1,a])
                points.add(a)
            z.append((a,b,flag,low,high))
        assert p==nex
        assert int(meta["visits"])<=8000
        assert int(meta["undecided"])==sum(row["kind"]=="u" for row in rows)
        unknown+=int(meta["undecided"])
        z.append((nex,0,"p" if side>0 else "m",0,0))
        intervals[j]=z
    def get(j,n):
        return next(u for u in intervals[j] if u[0]<=n and (not u[1] or u[1]>=n))
    for j in range(1<<r):
        for n in sampled:
            first,last,kind,lo,hi=get(j,n)
            raw=account[seed,arm,r,j,n]["raw"]
            v=D(raw)
            assert codes(v)==kind or kind=="u"
            if n<nex:
                den=2**160
                assert F(lo,den)-F(1,10**28)<=F(raw)<=F(hi,den)+F(1,10**28)
    assert sum(k[:3]==(seed,arm,r) for k in account)==len(sampled)*2**r
    stops=sorted(points)
    parts=[]
    for i,n in enumerate(stops):
        u=stops[i+1]-1 if i+1<len(stops) else 0
        pattern="".join(get(j,n)[2] for j in range(1<<r))
        if parts and parts[-1]["word"]==pattern:
            parts[-1]["end"]=u
            continue
        p=sum(k==("m" if j.bit_count()%2 else "p") for j,k in enumerate(pattern))
        parts.append(dict(**prefix,start=n,end=u,word=pattern,success=p,
            close=sum(k in "abz" for k in pattern),unknown=pattern.count("u")))
    print(arm,seed,"parts",len(parts),"unknown",unknown,
          "histogram",sorted(set(p["success"] for p in parts)))
    return parts


def run(write,prefix="turn_"):
    parts=grade.index(read(prefix+"leaves"),"seed arm r j a")
    probes=grade.index(read(prefix+"visits"),"seed arm r j")
    tests=grade.index(read(prefix+"audit"),"seed arm r j n")
    groups=inputs()
    domain={(i,a,r,j) for (i,a),(r,e,s) in groups.items() for j in range(1<<r)}
    assert {v[:4] for v in parts}==set(probes)=={v[:4] for v in tests}==domain
    rows=[]
    for (i,a),(r,e,s) in sorted(groups.items()):
        rows+=uncover(i,a,r,e,s,parts,probes,tests)
    table(prefix+"ranges",rows,write)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Assertions required")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write",action="store_true")
    run(p.parse_args().write)
