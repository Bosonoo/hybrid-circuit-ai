"""Rebuild article tables on product tails, matroid bases and cube sections.

Read only the public records. Repeat count identities and independent checks
on the reported intervals. Rerun study scripts for score-level checks.
"""
from collections import Counter
import argparse
import csv
from fractions import Fraction as F
from itertools import combinations_with_replacement
import json
from math import comb, prod
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from tiltmass import WEIGHTS


def rows(key):
    raw=(HERE/"metrics"/("tiltcut_"+key+"_001.csv")).read_text("ascii")
    return [{k:(v if k in ("family","weights","grid") else int(v))
             for k,v in r.items()} for r in csv.DictReader(raw.splitlines())]


def fmt(x):
    return f"{x:,}"


def lower(r,prefix=""):
    """Lower endpoint to six decimal places with no binary conversion."""
    a,b=r[prefix+"lo_ppm"],r[prefix+"hi_ppm"]
    assert 0<=a<=b<=a+2
    return f"{a//1000000:,}.{a%1000000:06}"


def factor(k,D):
    return F(D+1) if k==1 or D==1 else F(D*k**(k-1),(k-1)**(k-1))


def products():
    r={(a["k"],a["m"]):a for a in rows("shadow_product")}
    out=[]
    for k in (2,3,4,8,16,32,64):
        line=[str(k)]
        for m in (2,3,5,9):
            a=r[k,m]
            assert a["states"]==m**k
            assert a["z"]==(k-1)*(m-1)
            exact=F((k*(m-1))**k,a["z"]**(k-1))
            assert exact==factor(k,k*(m-1))
            assert a["lo_ppm"]<=10**6*exact<=a["hi_ppm"]
            line.append(lower(a))
        out.append(line)
    assert len(r)==28
    return out


def single():
    r={(a["family"],a["d"],a["k"]):a for a in rows("single")}
    out=[]
    for d in (4,8,16,32,64):
        a,b,c=r["cube",d,0],r["slice",d,d//2],r["slice",d,1]
        assert c["lo_ppm"]==c["hi_ppm"]==d*10**6
        assert a["lo_ppm"]<=factor(d,d)*10**6<=a["hi_ppm"]
        assert b["degree"]==d*d//4 and b["states"]==comb(d,d//2)
        out.append([str(d),lower(a),lower(a,"ratio_D_"),fmt(d*d//4),
                    lower(b),lower(b,"ratio_D_")])
    assert len(r)==15
    return out


def deletion():
    r={(a["family"],a["weighted"]):a for a in rows("shadow_deletion")}
    assert len(r)==8 and sum(a["families"] for a in r.values())==265208
    result=[]
    for name,label in (("bits","Four bits"),("trits","Two trits"),
                        ("slice","Two of five"),("tree","Trees on four")):
        a,b=r[name,0],r[name,1]
        assert a["families"]==b["families"]==2**a["vertices"]-1
        result.append([label,*[fmt(a[j]) for j in ("rank","vertices","D",
                                                  "families","equalities")],
                       fmt(b["equalities"])])
    return result


def cuts():
    old={(r["family"],r["d"],r["k"]):r for r in rows("shadow_old")}
    data=rows("weights")
    assert sum(a["meets"] for a in old.values())==13
    assert len(old)==len(data)==36
    q=[]
    for a in data:
        m,d,k=a["family"],a["d"],a["k"]
        b=old[m,d,k]
        assert len(a["weights"])==d
        assert a["assignments"]==(5**6-4**6-1 if m=="tree" else comb(d+3,4)-1)
        assert a["max_hi_ppm"]==b["upper_ppm"]
        upper=F(b["factor_num"],b["factor_den"])
        assert upper==factor(b["rank"],b["D"])
        assert a["max_hi_ppm"]<=upper*10**6
        if d==8 and k<=4 or m=="tree":
            label="Cube" if m=="cube" else ("Trees" if m=="tree" else "Slice "+str(k))
            q.append([label,a["weights"],str(a["after"]),lower(a,"max_"),
                      str(4*a["degree_bound"]),str(upper)])
    assert len(q)==6
    pri=[]
    for key,label in [("cube","Cubes"),("slice","Slices"),("tree","Trees")]:
        pri.append([label,*[fmt(sum(r[j] for r in data if r["family"]==key))
                           for j in ("assignments","polynomials","cuts","distinct_cuts")]])
    assert sum(r["cuts"] for r in data)==90922
    assert sum(r["distinct_cuts"] for r in data)==30028
    a,=rows("shadow_ternary")
    assert a["assignments"]==10**3 and a["constant"]==1
    assert (a["maximum_num"],a["maximum_den"])==(27,2)
    pri.append(["Ternary",*[fmt(a[k]) for k in ("assignments","distinct","cuts","distinct_cuts")]])
    return pri,q


def mass():
    by_case,ratios,design=[],[],[]
    data=rows("mass")
    for a in data:
        tag=a["grid"]
        w=WEIGHTS[tag]
        k=len(w)
        assert a["sites"]==k and a["points"]==prod(map(len,w))
        assert a["mass"]==prod(min(b) for b in w)
        assert a["total"]==prod(sum(b) for b in w)
        assert a["assignments"]==prod(3**len(b)-2**len(b) for b in w)
        assert a["constant"]==1
        # For k>=2 the equal-gap maxima are in one of two rescalings.
        if k>=2:
            assert a["optimal"]==2*prod(b.count(min(b)) for b in w)
        assert a["multiple_hi_ppm"]<=a["ceiling_lo_ppm"]<a["R_lo_ppm"]
        assert a["optimal"]<=a["projection_ties"]<=a["cuts"]
        design.append([tag,"   ".join("("+",".join(map(str,r))+")" for r in w),
                       str(a["points"]),str(F(a["mass"],a["total"]))])
        by_case.append([tag,*[fmt(a[r]) for r in ("assignments","polynomials","cuts",
                                                  "distinct_cuts","optimal","multiple")]])
        ratios.append([tag,lower(a,"z_"),lower(a,"R_"),lower(a,"ceiling_"),lower(a,"multiple_")])
    assert sum(a["cuts"] for a in data)==75240
    assert sum(a["projection_ties"] for a in data)==21196
    return design,by_case,ratios


def depth():
    items=rows("entropy")
    out=[]
    assert len(items)==24
    for d in range(2,8):
        data=[a for a in items if a["d"]==d]
        for a in data:
            q=a["q"]
            sums=Counter(sum(x) for x in combinations_with_replacement(range(q+1),d))
            cnt=v=0
            for t,times in sums.items():
                m,r=divmod(t,q)
                if bool(r)==a["fractional"]:
                    cnt+=times
                    v+=times*comb(d,m)*(d-m if r else 1)
            assert cnt==a["points"]
            assert a["directions"]==cnt*(2*d+5) and a["inspected"]==v*(2*d+6)
        out.append([str(d),*[fmt(sum(a["points"] for a in data if a["fractional"]==f))
                            for f in (0,1)],fmt(sum(a["directions"] for a in data)),
                    fmt(sum(a["inspected"] for a in data))])
    assert sum(a["inspected"] for a in items)==940200
    return out


def collect():
    sets,snaps=cuts()
    setup,sizes,limits=mass()
    return dict(products=products(),single=single(),deletion=deletion(),
                sets=sets,snaps=snaps,setup=setup,sizes=sizes,limits=limits,depth=depth())


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",type=Path)
    args=p.parse_args()
    tab=collect()
    if args.check:
        figs=json.loads(args.check.read_bytes())
        tables={k:v["data"] for k,v in figs.items() if "heads" in v}
        assert tables==tab
        print(len(tab),"tables match source measurements")
    else:
        print(json.dumps(tab))
