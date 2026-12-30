"""Independent arithmetic for the first-sized timing test. No model needed.

Generate three-letter truth strings by transposition. Enumerate all pair
sequences to count their orbits. Reconstruct effects directly from votes,
without loading the training or grading modules.
"""
import csv
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path

METRICS=Path(__file__).resolve().parent/"metrics"
TRACK=("ab ab","ab ac","ab bc","ab cd","bc ab","bc ad","bc bc","bc bd","bc de")


def path(line,j):
    pos="a"
    answers=[pos]
    for pair,flag in zip(line.split(),(j&2,j&1)):
        a,b=pair
        if flag:
            pos=b if pos==a else a if pos==b else pos
        answers.append(pos)
    return "".join(answers)


Y=[path(c,j)for c in TRACK for j in range(4)]


def key(p,q,a):
    return (int(a in p),int(a in q),len(set(p).intersection(q)))


@lru_cache(None)
def counts(n):
    pairs=list(combinations(range(n),2))
    freq=Counter(key(p,q,0) for p,q in product(pairs,pairs))
    result=[freq[key(*c.split(),"a")] for c in TRACK for _ in range(4)]
    assert len(freq)==9 and min(result)>=1 and sum(result)==n*n*(n-1)**2
    return result


def read(name):
    files=sorted(METRICS.glob(f"pairwire_weigh_{name}_*_001.csv"))
    assert files
    ret={}
    for p in files:
        with p.open(encoding="ascii")as f:
            for r in csv.DictReader(f):
                k=(int(r["seed"]),r["arm"],int(r["n"]),int(r["mask"]))
                votes=["".join(b)for b in zip(r["open"],r["first"],r["second"],strict=True)]
                assert len(votes)==36 and k not in ret
                ret[k]={j for j in range(36)if Y[j]==votes[j]}
    return ret


def collect(name):
    with (METRICS/f"pairwire_weigh_{name}_001.csv").open(encoding="ascii")as f:
        return list(csv.DictReader(f))


def difference(n,old,new):
    count=counts(n)
    raised=new-old
    lost=old-new
    movers=[r*(s!="aaa")for r,s in zip(count,Y)]
    both=[r*(j%4==3)for j,r in enumerate(movers)]
    assert sum(both)==(n-1)**3 and sum(movers)==(n-1)**2*(2*n-1)
    return {k:Fraction(sum(c[j] for j in raised)-sum(c[j]for j in lost),sum(c))
            for k,c in zip(("types","label","moved","both"),([1]*36,count,movers,both))}


def check():
    base,tick,levels=map(read,("ordinary","timing","profiles"))
    means=collect("means")
    changes=collect("changes")
    curves=collect("curve")
    assert len(curves)==2376 and len(changes)==216 and len(means)==24
    table={}
    for m in changes:
        i,a=int(m["seed"]),m["arm"]
        first=next((n for n in range(7,25) if len(base[i,a,n,0])<36),24)
        z=m["size"]
        n={"first":first,"twelve":12,"fourteen":14}[z]
        old=base[i,a,n,0]
        new=tick[i,a,n,32]
        assert n==int(m["n"]) and len(new)==36-int(m["after"])
        assert len(old)==36-int(m["before"])
        data=difference(n,old,new)
        assert all(Fraction(m[k])==q for k,q in data.items())
        assert int(m["match"])==int(new-old=={19}and old-new=={7,15})
        assert (i,a,z) not in table
        table[i,a,z]=data
        assert old==levels[i,a,n,0]and new==levels[i,a,n,8]
    for e in curves:
        i,a,n,j=int(e["seed"]),e["arm"],int(e["n"]),int(e["j"])
        new=levels[i,a,n,j]
        old=base[i,a,n,0]
        assert int(e["repair"])==len(new-old)
        assert int(e["spoil"])==len(old-new)
        assert all(Fraction(e[k])==q for k,q in difference(n,old,new).items())
    for m in means:
        a,z,b=m["arm"],m["size"],int(m["band"])
        starts=list(range(201,237))if not b else list(range(189+12*b,201+12*b))
        mean={k:sum(table[i,a,z][k]for i in starts)/len(starts)
              for k in ("types","label","moved","both")}
        assert int(m["count"])==len(starts)
        assert all(Fraction(m[k])==x for k,x in mean.items())
        assert int(m["reversal"])==int(mean["types"]>0>mean["moved"])
        if z=="first"and b==0:
            print(a,*mean.values())
    print(len(changes),"three-size checks",len(curves),"controls",len(means),"means")


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Keep assertions enabled")
    check()
