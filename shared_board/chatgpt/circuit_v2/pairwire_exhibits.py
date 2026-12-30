"""PAIRWIRE. Recompute tables and plotted values from the public evidence."""
import argparse
import csv
from decimal import Decimal as D,localcontext
from fractions import Fraction as Q
from math import comb
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent/"metrics"


def rows(name):
    with (HERE/f"pairwire_{name}_001.csv").open(encoding="ascii") as f:
        return [{k:int(x) if x.isdigit() else x for k,x in r.items()}
                for r in csv.DictReader(f)]


def f(x):
    return format(x,",")


def d(x,k=5):
    if type(x) is Q:
        x=D(x.numerator)/x.denominator
    return format(x,f",.{k}f").replace("-","−")


def audit(name,key):
    return sum(x[key] for x in rows(name))


def opt(n,r):
    k=D(n+r-2)
    v=(D(2*(n-3))/k).sqrt()
    x=min(D(r),max(D(1),(1+k*(v-1))/(2-v)))
    gap=lambda y:(r+2*y)/(r+2*y+n-3)-y/(r+y+n-2)
    return x,gap(x),gap(D(1)),gap(D(r))


def anon():
    data={}
    curves=[]
    tested=[]
    for n in (4,6,8,9,12,16,24,32,64,128,256,4096):
        r=4
        x,j,lo,hi=opt(n,r)
        l=Q(r+1,n+2*r-2)
        g=Q(2*r,n+2*r-2)
        tested.append([f(n),d(Q(2,n),6),d(l,6),d(x,4),d(j,6),d(g,6)])
    data["gaps"]=tested
    for n in range(4,65):
        r=4
        x,j,_,_=opt(n,r)
        z=D(2*r)/(n+2*r-2)
        curves.append([n,d(x,7),d(j/z,8),d(D(r+1)/(2*r),8)])
    integers=[]
    sr={(z["n"],z["R"]):z for z in rows("adaptive_rank")}
    assert len(sr)==348
    for z in rows("attention"):
        n,r=z["n"],z["R"]
        x,j,lo,hi=opt(n,r)
        integer=max(Q(r+2*k,r+2*k+n-3)-Q(k,r+k+n-2)for k in range(1,r+1))
        a=sr[n,r]
        assert integer==Q(a["best"],a["den"])
        assert abs(j*10**12-z["optimal"])<D("1.000001")
        assert abs((z["u"]-2*D(z["v"]).sqrt())/z["w"]-j)<D("1e-50")
        if (n,r) in [(6,4),(8,4),(9,4),(10,4),(12,4),(16,4),(24,4),(32,4),(32,12)]:
            integers.append([str(n),str(r),d(x),d(lo,7),d(hi,7),str(integer),d(j,7)])
    data["root"]=integers
    data["laws"]=[
        ["Original first holder","1","0","R","1"],
        ["Original second holder","0","1","R","0"],
        ["First empty class","1","2","x","0"],
        ["Second empty class","2","1","y","1"],
        ["Remaining sites","n − 4","n − 4","1","1"]]
    data["witness"]=[["L","p","i, p","z, f","i"],
                     ["M","z","i, z","p, f","i"],
                     ["N","z","i, p","z, f","f"]]
    return data,curves


def lengths():
    data={}
    cost=rows("precision_rate")
    saving=[]
    for z in cost:
        k=z["log2n"]
        n=1<<k
        d0=z["nonadaptive"]
        assert comb(d0-1,(d0-1)//2)<n<=comb(d0,d0//2)
        s=z["first"]
        assert z["q"]**(s-1)<n<=z["q"]**s
        j=z["second"]
        assert comb(j-1,(j-1)//2)<s+1<=comb(j,j//2)
        assert j+s==z["new"]
        c=200*z["cells"]
        lower=z["lower"]
        assert 4*c**lower>=n
        if lower>2:
            assert 4*c**(lower-1)<n
        saving.append([k,z["nonadaptive"],z["new"],z["lower"]])
    data["rates"]=[[f(r[k])for k in ("log2n","nonadaptive","q","first",
                           "second","new","lower")]for r in cost]
    data["cover"]=[]
    for label,key in [("Local","address_cover"),("Rank","terminal_cover")]:
        for r in rows(key):
            u=r.get("maxima",r.get("remain"))
            assert r["shorter"]==sum(comb(u,j)for j in (1,2,3))
            data["cover"].append([label,*[f(r[k])for k in ("n","criteria",
                "assignments","distinct")],f(u),f(r["shorter"])])
    shape=[]
    changes=[]
    for x in rows("length_map"):
        if x["n"]==256:
            p=x["p"]
            l=x["b"]
            t=x["d"]
            for k,u in ((t,x["capacity"]),(t-1,x["prior"])):
                power=[1]
                for _ in range(k):
                    power=[sum(power[max(0,j-l+1):j+1])
                           for j in range(len(power)+l-1)]
                assert max(power)==u
            shape.append([p,l,t])
            if p in (0,1,2,3,5,7,9,10,12,16):
                changes.append([f(p),f(l),f(x["prior"]),f(x["capacity"]),
                                f(t),f(x["bits"]),f(x["pairs"])])
    data["shape"]=changes
    a=Q(258)
    b=Q(259)
    g=2/a
    j=6/b-g
    beta=(2*g-Q(1,65536)-j)/g
    levels=[Q(101,100)*beta*(2**i-1)for i in range(8)]
    assert levels[-2]<=1<levels[-1]
    data["letters"]=[[f(i),d(u,7),d(g*(1-u),8),
                      d(beta+2*(a/b)*u,7),d(levels[i+1]-beta-2*(a/b)*u,7)]
                     for i,u in enumerate(levels[:-1])]
    data["checks"]=[]
    for z in rows("precision_batch"):
        if z["r"]!=2 or (z["n"]<256 and z["part"]!="99/100"):
            continue
        data["checks"].append([f(z[k])for k in ("n","q","first","second",
                                "active","passive","high")])
    return data,saving,shape


def examples():
    # Four transmitter pairs under two different inventory conventions.
    data={}
    choices=[(0,1),(0,0),(1,1),(1,0)]
    eff=[2*p-u for p,u in choices]
    background=sum(u for _,u in choices)
    assert background==2 and eff==[-1,0,1,2]
    data["binary"]=[]
    for j,(p,u) in enumerate(choices):
        sums=[str(background+eff[j]+e) if j!=k else "—"
              for k,e in enumerate(eff)]
        data["binary"].append([chr(65+j),str(p),str(u),str(eff[j]).replace("-","−"),*sums])
    data["grids"]=[]
    for z in rows("design"):
        a,b,n=z["a"],z["b"],z["n"]
        assert Q(z["gap"])==Q(1,2*b*(a-1)+(n-2)*(b-1))
        assert Q(z["r"])==Q(b*(a-1),b-1)
        if a in (2,3,7) and b in (2,3,4,7):
            data["grids"].append([str(z[k])for k in ("n","a","b","r","gap",
                "near","equal")]+[f(z["trials"])])
    data["reals"]=[]
    for n,r,k,t in [(4,1,4,1),(4,2,4,1),(6,2,6,1),(6,2,6,2),(6,2,6,3),
                    (16,4,12,2),(24,4,17,4),(256,2,256,1),(256,2,256,4)]:
        b=2
        while b**t<k:
            b+=1
        y=Q(1,2*(n+2*r-2)*(b-1))
        data["reals"].append([f(x)for x in (n,r,k,t,b)]+[str(r*y),str((r+1)*y)])
    data["stress"]=[]
    for a,b in zip(rows("precision_groups"),rows("precision_reduction"),strict=True):
        assert (a["n"],a["r"])==(b["n"],b["r"])
        data["stress"].append([f(a["n"]),str(a["r"]),f(b["used"])] +
                               [f(a[k])for k in ("groups","worlds","at_J","beyond_J")])
    return data


def ledger():
    keys=[
        ("Fixed bit","bit","arms","role cases"),
        ("Anonymous local","attention","weight_trials","weights"),
        ("Anonymous rank","adaptive_rank","weights","weights"),
        ("Anonymous rank","adaptive_rank","messages","binary patterns"),
        ("Addressed local","address","assignments","placements"),
        ("Terminal ranks","terminal_scores","events","histories"),
        ("Scalar reductions","precision_reduction","columns","columns"),
        ("Product widths","length_map","pairs","ordered pairs"),
        ("First feedback code","feedback_transcripts","states","transitions"),
        ("Two batches, A","precision_batch","active","cutoff strings"),
        ("Two batches, B","precision_batch","passive","cutoff strings"),
        ("Known or unknown","symbols","receivers","decodings"),
        ("Finite messages","alphabet","subsets","subsets"),
        ("Alphabet design","design","trials","grid choices")]
    return [[label,f(len(rows(name))),f(audit(name,k)),unit]
            for label,name,k,unit in keys]


def endgame():
    lengths=rows("frontier_map")
    three=rows("frontier_three")
    extra=rows("cascade")
    sinks=rows("tail_sinks")
    budgets=[x for x in rows("precision_rate")if x["log2n"]<=128]
    assert len(three)==6 and len(lengths)==128 and len(extra)==61
    assert sum(x["lower"]==x["upper"] for x in lengths)==94
    assert sum(x["fixed"]>x["upper"]for x in lengths)==61
    assert sum(x["fixed"]>x["upper"]and x["sharp"] for x in lengths)==28
    assert sum(x["paths"]for x in extra)==13325966
    assert sum(x["tested"]for x in sinks)==201600
    assert all(x["hidden"]==x["collapsed"]and x["sinks"]==2 for x in sinks)
    assert sum(x["queries"]for x in three)==7054682
    front=[[f(s[k])for k in ("p","b","q","fixed","lower","upper")]
           for s in lengths if s["n"]==256 and s["p"]in
           (0,8,16,24,32,36,40,64,80,96,128,512,1400,1440,1450)]
    foldq=[[f(s[k])for k in
            ("n","p","copies","b","fixed","active","passive","queries")]
           for s in three]
    third=[]
    for s in budgets:
        n=1<<s["log2n"]
        v=next(x for x in extra if x["n"]==n and x["r"]==2)
        assert v["two"]==s["new"] and v["three"]==s["first"]+3
        assert v["q"]==s["q"]>=s["first"]+1
        third.append([f(s[k])for k in ("log2n","first","second","nonadaptive","new")]
                      +[f(v["three"])])
    return dict(front=front, foldq=foldq, third=third)


def collect():
    with localcontext() as ctx:
        ctx.prec=78
        data,a=anon()
        z,b,c=lengths()
        data.update(z)
        data.update(examples())
        data["audit"]=ledger()
        data.update(endgame())
        return data,dict(preference=a,prices=b,terrace=c)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",type=Path)
    args=parser.parse_args()
    tables,series=collect()
    if args.check:
        figs=json.loads(args.check.read_bytes())
        assert tables=={k:v["data"]for k,v in figs.items()if "heads"in v}
        for k,v in series.items():
            assert figs[k]["rows"]==v
        print(len(tables),"tables and",len(series),"series match")
    else:
        print(json.dumps([tables,series]))
