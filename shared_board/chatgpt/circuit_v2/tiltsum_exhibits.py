"""Independent scalar values, top witnesses, and manuscript displays."""
from pathlib import Path
from collections import Counter
from decimal import Decimal as D, localcontext
from math import comb
import sys
import argparse
import json

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import tiltcut_exhibits as base
import tiltedge_exhibits as prior


def lower(v,p):
    return prior.shown(v,p)


def maxima(y):
    # Verify the actual reported witness, reconstructing the generating
    # polynomial from its group counts via binomial multiplicities.
    import itertools
    from math import prod
    from tiltcut import interval
    k,l=y["rank"],y["other"]
    for key,p in [("one","first_max"),("other","multi_max")]:
        word=y[key+"_list"]
        groups=Counter(map(int,word[1:]))
        assert word[0]=="s" and len(word)==k+l+1 and max(groups)<=4
        cut=y[key+"_cut"]
        count=Counter()
        for ns in itertools.product(*(range(n+1) for n in groups.values())):
            if sum(ns)!=k:
                continue
            score=sum(d*c for d,c in zip(groups,ns,strict=True))
            count[score]+=prod(comb(n,c) for n,c in zip(groups.values(),ns,strict=True))
        assert sum(count.values())==comb(k+l,k)
        assert cut in count and sum(c for j,c in count.items() if j>cut)==y[key+"_size"]
        a,b=interval(tuple(sorted(count.items())),cut,72)
        assert a*1000000<=y[p+"_hi"] and b*1000000>=y[p+"_lo"]


def compare(t):
    k,l=t["rank"],t["other"]
    d=k*l
    with localcontext() as ctx:
        ctx.prec=74
        # Stationary mean distance = 1. Work directly with z.
        co=[comb(k,j)*comb(l,j) for j in range(k+1)]
        a,b=D(0),D(1)
        for _ in range(172):
            mid=(a+b)/2
            slope=sum((j-1)*c*mid**j for j,c in enumerate(co))
            if slope>0:
                b=mid
            else:
                a=mid
        z=(a+b)/2
        K=sum(c*z**j for j,c in enumerate(co))/z
        prior.shown(t,"sharp",K)
        r=lambda j:j*((D(1)/j).exp()-1)
        e=D(1).exp()
        if k==3:
            B=e*18*d/(25*r(k))
        else:
            B=e*3*(d-1)/(2*(r(k)+r(l)))
        assert B<K
        prior.shown(t,"cap",B)
        if "prev_lo" in t:
            prior.shown(t,"share",B/K)
            prior.shown(t,"prev",min(prior.direct(k,l),prior.direct(l,k)))


def collect():
    out=prior.collect()
    from csv import DictReader
    f=HERE/"metrics/tiltcut_uniform_001.csv"
    cases=[{k:(x if k.endswith("_list") else int(x)) for k,x in r.items()}
           for r in DictReader(f.read_text("ascii").splitlines())]
    data=base.rows("uniform_bounds")
    charges=base.rows("charges")
    old={(a["rank"],a["other"]):a for a in base.rows("link_bounds")}
    assert len(cases)==20 and len(charges)==12 and len(data)==16
    T,U,V=[],[],[]
    for t in cases:
        k,l=t["rank"],t["other"]
        compare(t)
        maxima(t)
        assert t["unresolved"]==0 and t["ties"]==4
        assert t["trials"]==comb(k+l+3,4)-1
        assert t["multi_max_hi"]<t["cap_lo"]<t["sharp_lo"]
        assert t["first_max_hi"]>=t["sharp_lo"] and t["first_max_lo"]<=t["sharp_hi"]
        T.append([str(k),str(l),base.fmt(t["trials"]),base.fmt(t["first"]),
                  base.fmt(t["multiple"]),lower(t,"sharp"),
                  lower(t,"multi_max"),str(t["other_size"])])
    for t in data:
        compare(t)
        k,l=t["rank"],t["other"]
        if (k,l) in old:
            q=old[k,l]
            for end in ("lo","hi"):
                assert t["sharp_"+end]==q["vertex_"+end]
                assert t["prev_"+end]==min(q["two_"+end],q["dual_"+end])
        U.append([str(k),str(l),lower(t,"prev"),lower(t,"sharp"),
                  lower(t,"cap"),lower(t,"share")])
    for t in charges:
        k,l=t["rank"],t["other"]
        assert t["light"]+t["special"]+t["neighbor"]==t["members"]
        assert t["lists"]==t["full"]==comb(k+l+2,3)-1
        V.append([str(k),str(l),"5/4" if t["divisor"]==4 else "2",
                 *[base.fmt(t[j]) for j in ("panels","light","neighbor","special","crosses")]])
    out.update(uniformtest=T,uniformcap=U,charges=V)
    return out


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",type=Path)
    args=parser.parse_args()
    result=collect()
    if args.check:
        figs=json.loads(args.check.read_bytes())
        tables={k:v["data"] for k,v in figs.items() if "heads" in v}
        assert tables==result and figs["shellratio"]["rows"]==result["single"]
        print(len(result),"tables and normalized series match source measurements")
    else:
        print(json.dumps(result))
