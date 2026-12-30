"""Verify edge tables and compare the bounds using separate scalar formulas."""
from pathlib import Path
from decimal import Decimal as D, localcontext
from math import comb
import sys
import argparse
import json

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import tiltcut_exhibits as base
import tiltfork_exhibits as prior


def shown(r,p,v=None):
    a,b=r[p+"_lo"],r[p+"_hi"]
    assert 0<a<=b<=a+2
    if v is not None:
        # This is a check on printing. See tiltedge for rational enclosures.
        assert D(a)-D("1e-45")<=v*1000000<=D(b)+D("1e-45")
    return base.lower(dict(lo_ppm=a,hi_ppm=b))


def direct(k,l):
    A=D((k-1)*comb(l,2))
    B=D((k-2)*l)
    z=( (B*B+4*A).sqrt()-B )/(2*A)
    assert 0<z<=1
    return (1+2*l*z+comb(l,2)*z*z).sqrt()**k/z


def collect():
    out=prior.collect()
    G=base.rows("edges")
    T=base.rows("steps")
    E=base.rows("link_bounds")
    assert len(G)==len(T)==63 and len(E)==14
    data=[]
    with localcontext() as ctx:
        ctx.prec=68
        for n in range(4,25):
            a,b,c=sorted([r for r in G if r["n"]==n],key=lambda v:v["minimum"])
            assert [r["minimum"] for r in (a,b,c)]==[1,2,3]
            assert a["attained"]>0 and c["attained"]>0
            assert a["unresolved"]==b["unresolved"]==c["unresolved"]==0
            s=sorted([r for r in T if r["n"]==n],key=lambda v:v["denominator"])
            assert [v["denominator"] for v in s]==[4,16,64]
            two=direct(2,n-2)/2
            tri=min(D(1),(D(comb(n-3,2))/3)**D("-.5")) if n>4 else D(1)
            tri=1/tri+(n-3)+(D(comb(n-3,2))/3)*tri
            assert (tri>two)==(n>=20)
            shown(a,"predicted",two*2)
            assert b["observed_lo"]<=b["predicted_hi"]
            assert all(lft["share_lo"]<=rgt["share_hi"]
                       for lft,rgt in zip(s,s[1:]))
            data.append([str(n),shown(b,"predicted",two),shown(c,"predicted",tri),
                        shown(b,"observed"),*[shown(v,"share") for v in s]])
        comparisons=[]
        for row in E:
            k,l=row["rank"],row["other"]
            old=k*l*min((D(d)/(d-1))**(d-1) for d in [k,l])
            comparisons.append([str(k),str(l),shown(row,"vertex"),
                                shown(row,"two",direct(k,l)),shown(row,"dual",direct(l,k)),
                                shown(row,"old",old)])
    out.update(edgetest=data,linkcost=comparisons)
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
