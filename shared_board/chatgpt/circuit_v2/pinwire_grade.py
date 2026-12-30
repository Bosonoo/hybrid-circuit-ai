"""PINWIRE and INKWIRE. Public regrading from finite histories and intervals."""
import argparse
import csv
from decimal import Decimal as D, localcontext
from fractions import Fraction
import itertools
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pairwire import BASE, table

S=2**160
ARM=("slots","tied")
TAPS=(1,2,3,4)
WORDS="abcdefghij"


def read(group,name):
    f=BASE/("pairwire_pin_"+group+"_"+name+"_001.csv")
    with f.open("r",encoding="ascii",newline="") as stream:
        return list(csv.DictReader(stream))


def index(data,fields):
    keys=fields.split()
    out={}
    for row in data:
        h=tuple(int(row[k]) if k!="arm" else row[k] for k in keys)
        assert h not in out
        out[h]=row
    return out


def interval(v):
    a,b=int(v["low"]),int(v["high"])
    assert a<=b
    q=int(a>0)-int(b<0)
    assert q==int(v["sign"])
    z=Fraction(v["decimal"])
    assert (z>0 if q==1 else z<0 if q==-1 else True)
    # Printed decimal witnesses have been rounded to 29 significant digits.
    assert max(Fraction(a,S)-z,z-Fraction(b,S))<=abs(z)/10**28
    return a,b


def contrast(terms,pool,r):
    assert set(terms)==set(itertools.product(range(2**r),range(r+1)))
    assert set(pool)==set(range(-1,r+1))
    rows={k:interval(t) for k,t in terms.items()}
    target={k:interval(t) for k,t in pool.items()}
    assert (max(rows[j,0][0] for j in range(2**r)),
            min(rows[j,0][1] for j in range(2**r)))==target[-1]
    for k in range(r+1):
        lo=hi=0
        for j in range(2**r):
            a,b=rows[j,k]
            if bin(j).count("1")%2:
                lo-=b
                hi-=a
            else:
                lo+=a
                hi+=b
        assert (lo//2**r,-((-hi)//2**r))==target[k]
        if k<r:
            assert lo<=0<=hi
    b,c=pool[-1],pool[r]
    return dict(b=int(b["sign"]),c=int(c["sign"]),bias=b["decimal"],
                effect=c["decimal"],uncertainty=target[r][1]-target[r][0])


def truth(r,j):
    # Independent value swaps, including the intermediate decision in each layer.
    state=[0]*(2*r+2)
    state[j%2]=1
    path=[j%2]
    for t in range(r):
        turn=(j>>t)%2 if t else 0
        for l in (0,1):
            a=2*t+((l+turn)%2)
            b=2*t+2+l
            state[a],state[b]=state[b],state[a]
            path.append(state.index(1))
    assert path[-1]==2*r+bin(j).count("1")%2
    return "".join(WORDS[t] for t in path)


def widths(r,cold):
    out=sorted(set([2*r+2]+[n for n in (6,12,24,48,96,192,384,768,1536) if n>=2*r+2]))
    if cold:
        return [min(n for n in out if n>=6),12,1536]
    return out


def check(rows,reported,r,n):
    assert set(rows)==set(range(2**r))
    raw=[]
    refs=[]
    wins=[]
    for j,item in rows.items():
        goal=truth(r,j)
        top=item["top"]
        assert len(top)==len(goal) and goal==item["truth"]
        # The requested widths cannot produce a single background competitor.
        assert n-2*r-2!=1 and set(top)<=set(WORDS[:2*r+2]+"x")
        a=float(item["gap"])
        v=D(item["reference"])
        assert v.is_finite() and abs(a)<=12.0000001 and abs(a-float(v))<1e-8
        assert (a>1e-6)==(v>D("0.000001"))
        assert (a< -1e-6)==(v<D("-0.000001"))
        agree=[a>1e-6,top[-1]==goal[-1],top==goal]
        assert agree==[bool(int(item[k])) for k in ("pair","final","through")]
        assert agree==sorted(agree,reverse=True)
        if top[-1] in WORDS[2*r:2*r+2]:
            assert agree[1] or a < -1e-6
        raw.append(a)
        refs.append(v)
        wins.append(agree)
    b=len(raw)
    q=[sum(z) for z in zip(*wins,strict=True)]
    assert q==[int(reported[k]) for k in ("pair","final","through")]
    assert int(reported["explicit"])==int(n<=96) and int(reported["rows"])==b
    mean=math.fsum(raw)/b
    assert min(raw)==float(reported["worst"]) and mean==float(reported["mean"])
    # Bounds for rounding the b summands and the stored mean independently.
    # Compare in absolute units near a zero contrast.
    with localcontext() as ctx:
        ctx.prec=96
        w=D(reported["reference"])
        assert abs(sum(refs)/b-w)<D("1e-25") and abs(float(w)-mean)<1e-8
    return q,w,mean


def group_rows(q,i,a,r):
    return {k[3:]:v for k,v in q.items() if k[:3]==(i,a,r)}


def score(group,seeds,cold):
    pre="cold_" if cold else ""
    def seq(name):return read(group,pre+name)
    key="seed arm r "
    term=index(seq("terms"),key+"j k")
    aggregate=index(seq("contrast"),key+"k")
    widths_data=index(seq("width"),key+"n")
    visits=index(seq("finite") if cold else
                 [v for r in TAPS for v in seq("finite_"+str(r))],key+"n j")
    n=len(seeds)*len(ARM)
    assert len(term)==n*sum(2**r*(r+1) for r in TAPS)
    assert len(aggregate)==n*sum(r+2 for r in TAPS)
    assert len(widths_data)==n*sum(len(widths(r,cold)) for r in TAPS)
    assert len(visits)==n*sum(len(widths(r,cold))*2**r for r in TAPS)
    out={}
    statistic=[]
    for i,a,r in itertools.product(seeds,ARM,TAPS):
        data=group_rows(term,i,a,r)
        focus={k:v for (k,),v in group_rows(aggregate,i,a,r).items()}
        activity=contrast(data,focus,r)
        trials=group_rows(visits,i,a,r)
        for size in widths(r,cold):
            panel=widths_data[i,a,r,size]
            rows={j:z for (w,j),z in trials.items() if w==size}
            q,hp,fp=check(rows,panel,r,size)
            out[i,a,r,size]=dict(**activity,pair=q[0],final=q[1],through=q[2],
                                 full=int(q[2]==2**r))
            with localcontext() as ctx:
                ctx.prec=88
                delta=abs(hp-D.from_float(fp))
                statistic.append(dict(seed=i,arm=a,r=r,n=size,cold=int(cold),
                    error=format(delta,".5e"),buried=int(abs(hp)<=delta),
                    opposite=int(hp*D.from_float(fp)<0),under=int(abs(hp)<D("1e-12")),
                    percent=int(100*delta>=abs(hp) and delta>0)))
    return out,statistic

def summarize(seed,arm,early,trained):
    def at(group,label):
        z=[group[seed,arm,r,widths(r,True)[0]] for r in TAPS]
        return {label+"_both":int(all(t["b"] and t["c"] for t in z)),
                label+"_plus":int(all(t["c"]==1 for t in z)),
                label+"_complete":sum(t["full"] for t in z),
                label+"_histories":sum(t["through"] for t in z)}
    d=dict(seed=seed,arm=arm,**at(early,"cold"),**at(trained,"trained"))
    d.update(improve=int(d["trained_complete"]>d["cold_complete"]),
             loss=int(d["trained_complete"]<d["cold_complete"]))
    return d


def gates(arm,summary):
    rows=[v for v in summary if v["arm"]==arm]
    q=[k for k in rows[0] if k not in ("seed","arm")]
    value={k:sum(row[k] for row in rows) for k in q}
    n=len(rows)
    assert n in (3,12)
    checks={key+"_gate":int(value[key]>=9) if n==12 else -1
            for key in ("trained_both","trained_plus","cold_both","improve")}
    return dict(arm=arm,count=n,**value,**checks)


def grade(group,write=False):
    assert group in ("dev","rep")
    seeds=range(1,4) if group=="dev" else range(101,113)
    cold,stats=score(group,seeds,True)
    after,extra=score(group,seeds,False)
    students=[summarize(i,a,cold,after) for i,a in itertools.product(seeds,ARM)]
    verdict=[gates(a,students) for a in ARM]
    paired=[]
    for k,before in cold.items():
        i,a,r,n=k
        now=after[k]
        paired.append(dict(seed=i,arm=a,r=r,n=n,
                    **{"cold_"+c:x for c,x in before.items()},
                    **{"trained_"+c:x for c,x in now.items()},
                    change=int(now["c"]*before["c"]==-1),
                    larger=int(abs(D(now["effect"]))>abs(D(before["effect"]))),
                    repair=int(now["full"]>before["full"]),spoil=int(now["full"]<before["full"])))
    for name,rows in (("paired",paired),("students",students),
                      ("precision",stats+extra),("summary",verdict)):
        table("pin_"+group+"_"+name,rows,write)
    for row in verdict:
        print(row)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("group",choices=("dev","rep"))
    p.add_argument("--write",action="store_true")
    a=p.parse_args()
    grade(a.group,a.write)
