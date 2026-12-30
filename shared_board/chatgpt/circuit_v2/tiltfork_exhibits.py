"""Printable results for the exact second constant on unequal products."""
from pathlib import Path
from math import prod
from fractions import Fraction
import argparse
import json
import sys
import csv

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import tiltcut_exhibits as base
import tiltsplit_exhibits as prior
from tiltfork import WEIGHTS, ADDED, NEW, PLUS
from tiltcut import interval


def two(w):
    # Build the probability coefficients by scoring membership in
    # the proposed box. No Q-curve or path optimizer is called here.
    bounds=[]
    for site in range(len(w)):
        p=[1]
        for i,row in enumerate(w):
            yes=sum(sorted(row)[:(2 if i==site else 1)])
            no=sum(row)-yes
            p=[no*x+yes*y for x,y in zip(p+[0],[0]+p)]
        assert sum(p)==prod(sum(a) for a in w)
        spec=tuple((j,v) for j,v in enumerate(p) if v)
        assert len(spec)>=2 and spec[-2][0]+1==len(w)
        bounds.append(interval(spec,len(w)-1,74))
    return tuple(max(group) for group in zip(*bounds))


def collect():
    out=prior.collect()
    data=(HERE/"metrics"/"tiltcut_fork_001.csv").read_text("ascii").splitlines()
    rows=[{k:(v if k=="grid" else int(v) if v else None)
           for k,v in r.items()} for r in csv.DictReader(data)]
    assert [r["grid"] for r in rows]==list("ABCDEFGHIJKLMNOPQRSTUVWX")
    old={r["grid"]:r for r in base.rows("split")}
    earlier={r["grid"]:r for r in base.rows("pair")}
    regular = {j:tuple((1,)*m for m in v) for j,v in NEW.items()}
    plans={**ADDED,**WEIGHTS,**regular,**PLUS}
    proofs=[]
    factors=[]
    for row in rows:
        tag=row["grid"]
        w=plans[tag]
        assert row["uncertain"]==row["no_certificate"]==0
        assert 0<row["ties"]<=row["multi"]-row["three"]
        assert row["three_hi"]<row["sharp_lo"]
        l,h=two(w)
        assert row["sharp_lo"]<=10**6*h and row["sharp_hi"]>=10**6*l
        assert 10**6*(h-l)<Fraction(1,10**6)
        if tag in earlier:
            assert row["multi"]==earlier[tag]["multiple"]
            assert row["sharp_lo"]<=earlier[tag]["multiple_hi_ppm"]
            assert row["sharp_hi"]>=earlier[tag]["multiple_lo_ppm"]
        if tag in old:
            assert (row["assignments"],row["cuts"])==(old[tag]["assignments"],old[tag]["cuts"])
        else:
            assert row["tilt_checks"]==row["three"]
            assert row["distinct_events"]<=row["three"]
            assert row["assignments"]==prod(3**len(t)-2**len(t) for t in w)
            proofs.append([tag,*[base.fmt(row[k]) for k in
                           ("assignments","cuts","three","distinct_events",
                            "path_count","most_paths","projection_above")]])
        def number(name):
            a,b=row[name+"_lo"],row[name+"_hi"]
            return base.lower(dict(lo_ppm=a,hi_ppm=b))
        factors.append([tag,base.fmt(row["multi"]),base.fmt(row["ties"]),
                        number("earlier") if tag!="A" else "–",number("sharp"),
                        number("three") if row["three"] else "–"])
    out.update(forkratio=factors,forkpaths=proofs)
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
