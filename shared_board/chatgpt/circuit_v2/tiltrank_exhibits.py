"""TILTRANK. Independently recalculate the printed examples and displays."""
import argparse
import csv
import json
from fractions import Fraction as F
from itertools import product
from math import prod, comb
from decimal import Decimal as D, localcontext
from pathlib import Path

HERE=Path(__file__).resolve().parent/"metrics"


def rows(name):
    with (HERE/f"tiltcut_{name}_001.csv").open(encoding="ascii") as stream:
        return [{k:int(x) if x.lstrip("-").isdigit() else x for k,x in r.items()}
                for r in csv.DictReader(stream)]


def fmt(k):
    return format(k,",")


def decimal(r):
    return D(r.numerator)/r.denominator


def show(z,k=3):
    return format(z,f",.{k}f").replace("-","−")


def sci(z):
    return format(z,".2E").replace("E-","e−").replace("E+","e+")


def chk(z,row,k,e=6):
    v=z*10**e
    assert D(row[k+"_lo"])-D("1e-36")<=v<=D(row[k+"_hi"])+D("1e-36")


def beta(q,j):
    if j*(q-1)<=q:
        return q**j
    return F((q-1)*j**j,(j-1)**(j-1))


def theory():
    assert len(rows("size_faces"))==88 and len(rows("scale_faces"))==177
    for name in ("size_faces","scale_faces"):
        for row in rows(name):
            q=row.get("q",2)
            j=row["restriction"] if q==2 else row["j"]
            r=F(row["numerator"],row["denominator"])
            assert r==beta(q,j)
            assert row["minimum"]==row["size"]==q**(row["n"]-j)
            chk(decimal(r),row,"grid" if q==2 else "best")
    limits=[]
    for j in (0,1,2,3,4,6,8,12):
        m=2**(12-j)
        b=decimal(beta(2,j))
        h=(m*b).ln()/D(2).ln()
        if j<=2:
            h=D(12)
        limits.append([str(j),fmt(m),show(b,4),show(m*b,3),show(h,4),show(12-h,4)])
    cost=[]
    for row in rows("size_cost"):
        j=row["j"]
        b=decimal(beta(2,j))
        g=j*D(2).ln()-b.ln()
        old=decimal(beta(2,row["ambient"]))
        chk(b,row,"factor")
        chk(old,row,"allbits")
        chk(g,row,"cost")
        if j>2:
            chk(b/g,row,"factor_per_nat")
        cost.append([fmt(j),show(b),show(g,4),show(old/b,2),show(b/g,4) if j>2 else "—"])
    # Exact word ratios to the mean threshold with 4 equal biased bits.
    plot=[]
    for k in (249,250):
        t=F(k,1000)
        o=(1-t)/t
        ratios=[]
        passed=[]
        for u in range(5):
            lograt=(decimal(4*t)-u)*decimal(o).ln()
            passing=o**(4*k-u*1000)>=1
            ratios.append(show(lograt,6))
            passed.append(int(passing))
        m=sum(s*comb(4,j) for j,s in enumerate(passed))
        assert m==(1 if k==249 else 5)
        plot.append(dict(k=k,logs=ratios,passing=passed,size=m))
    return dict(limits=limits,cost=cost),plot


def groups():
    data={}
    for k,name in [("Bit, fair","fair"),("Bit, mixed","mixed"),
                   ("Uniform","uniform"),("Unequal","unequal")]:
        first=name in ("fair","mixed")
        selected=[r for r in rows("sizes" if first else "scale") if r["kind"]==name]
        total=lambda c:sum(d[c] for d in selected)
        cuts=total("cuts")
        noninteger=cuts-total("powers") if first else total("noninteger")
        p=[total(x) for x in ("endpoint","face","strict")]
        fixed=[total(x) for x in (("direct_full","direct_tie","direct_lt") if first else
                                  ("fixed_full","fixed_tie","fixed_strict"))]
        assert sum(p)==cuts and sum(fixed)==4*cuts
        data[k]=[total("lists"),cuts,noninteger,*p,4*cuts,*fixed]
    data["All"]=[sum(seq) for seq in zip(*data.values(),strict=True)]
    out1=[[k]+list(map(fmt,nums[:6])) for k,nums in data.items()]
    out2=[[k]+list(map(fmt,nums[6:])) for k,nums in data.items()]
    assert sum(s["strict"] for s in rows("size_split"))==48484
    grid=sorted(rows("scale_split"),key=lambda v:F(v["q"],v["base"]))
    assert sum(v["full_positive"] for v in grid)==97200
    T=[]
    for v in grid:
        q=F(v["q"],v["base"])
        assert v["positive"]+v["negative"]==8100
        assert v["full_positive"]==8100
        T.append([str(q),fmt(v["negative"]),fmt(v["full_negative"]),
                  fmt(v["derivative"]),fmt(v["min_billion"]),fmt(v["min_hi_billion"])])
    for r in rows("scale_slack"):
        # Independent evaluation at the targeted near miss.
        T0=D(r["q"]-1)
        h,d,v=D(".5"),D(".501"),D(".3")
        s=d-(d-h)*v
        c=(d-h)/(1-d)
        x,y=v*h/s,v*(1-h)/(1-s)
        f=lambda t:(1+t*T0).ln()
        L=f(1)
        z=(1+c).ln()
        R=(1+v*c).ln()-s*(1+v*c/s).ln()
        red=z*f(v)-s*(1+c/h).ln()*f(x)-L*R
        kept=red+(L-z)*(f(v)-s*f(x)-(1-s)*f(y))
        chk(red,r,"reduced",15)
        chk(kept,r,"kept",15)
    for r,u,v in zip(rows("scale_negative"),(60,16),(8,4),strict=True):
        chk(D(u),r,"actual")
        chk(decimal(beta(2,v)),r,"false")
    return dict(grids=out1,fixtable=out2,slack=T)


def word_tables():
    entries=[]
    for i in (2,3,4,1,5):
        general=i in (1,5)
        scans=[r for r in rows("rank_likelihood" if general else "rank")
               if r["first" if general else "q"]==i]
        label="Ref. "+str(i) if general else "q = "+str(i)
        totals=[sum(r[k] for r in scans) for k in
                ("lists","zeros","ties","noninteger","equal","strict")]
        assert totals[0]==totals[4]+totals[5]
        entries.append([label,*map(fmt,totals)])
    caps=[]
    choices={}
    for r in rows("rank_caps"):
        j,n,q=r["j"],r["n"],r["q"]
        if q not in choices:
            choices[q]=sorted(x for x in product(range(9),repeat=q)
                              if sum(x)==8 and list(x)==sorted(x,reverse=True))
        sites=[choices[q][int(a,16)] for a in r["sites"][1:]]
        L=prod(w**w for s in sites for w in s if w)
        assert L==r["exact_L"]
        powers=[prod(z)**8 for z in product(*sites)]
        assert sum(g>=L for g in powers)==r["M"]<=r["cap"]==q**(n-j)
        assert sum(g==L for g in powers)==r["tied"]
        h=n*D(8).ln()-D(L).ln()/8
        u=(D(r["cap"])*decimal(beta(q,j))).ln()
        chk(h,r,"source")
        chk(u,r,"limit")
        if n=={2:10,3:6,4:4}[q] and j in (1,2,3,n):
            caps.append([str(q),str(n),str(j),fmt(r["cap"]),fmt(r["M"]),
                         show(h,5),show(u,5),r["sites"]])
    index={}
    for r in rows("rank_limit"):
        Q=F(r["q"],r["base"])
        j,k=r["j"],r["digits"]
        z=F(r["error_num"],r["error_den"])
        p=decimal(z)
        b=decimal(1-1/Q)
        limit=decimal(Q**j/beta(Q,j)).ln()
        cost=j*((1-p)*((1-p)/(1-b)).ln()+p*(p/b).ln())
        assert 0<j*p<1 and 0<p<b
        chk(limit,r,"limit",15)
        chk(cost,r,"entropy_cost",15)
        chk(cost-limit,r,"gap",15)
        index[Q,j,k]=(limit,cost-limit)
    assert len(index)==168
    approach=[]
    for q,j in [(F(3,2),3),(F(3,2),4),(2,2),(2,3),(F(5,2),4),(3,12),
                (4,100),(16,12),(256,1000)]:
        l=index[q,j,2][0]
        approach.append([str(q),fmt(j),show(l,4)]+[sci(index[q,j,k][1]) for k in (2,4,6)])
    negative=[]
    for r in rows("rank_negative"):
        n=r["n"]
        m=D(2**n)
        h=(m+1).ln()-2*D(2).ln()/(m+1)
        a=decimal(beta(2,n)).ln()
        chk(h,r,"entropy")
        chk(a,r,"false")
        negative.append([str(n),show(h,5),show(a,5),show(h-a,5),
                         show(m.ln()-h,7)])
    return dict(ranked=entries,caps=caps,approach=approach,disprove=negative)


def collect():
    with localcontext() as ctx:
        ctx.prec=91
        tables,plot=theory()
        tables.update(groups())
        tables.update(word_tables())
    return tables,plot


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",type=Path)
    args=parser.parse_args()
    result,jump=collect()
    if args.check:
        figs=json.loads(args.check.read_bytes())
        tables={k:v["data"] for k,v in figs.items() if "heads" in v}
        assert tables==result and figs["meanstep"]["rows"]==jump
        assert figs["ratios"]["rows"]==tables["cost"]
        print(len(result),"tables and two series match independent calculations")
    else:
        print(json.dumps([result,jump]))
