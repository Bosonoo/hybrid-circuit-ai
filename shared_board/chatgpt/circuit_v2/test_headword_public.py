"""Recount the individual and joint accuracy of practice and edited prompts."""
import argparse
from collections import defaultdict
import csv
import re
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import headword_totals as t

ROOT=Path(__file__).resolve().parent/"metrics"


def read(prefix):
    def parse(x):
        if re.fullmatch("[01]{12}",x):return x
        if re.fullmatch("-?[0-9]{1,9}",x):return int(x)
        try:return float(x)
        except ValueError:return x
    out=[]
    for i,p in enumerate(sorted(ROOT.glob(prefix+"_[0-9][0-9].csv")),1):
        assert p.stem.endswith("_%02d"%i)
        with p.open(encoding="utf8",newline="")as f:
            out.extend({k:parse(v)for k,v in z.items()if v!=""} for z in csv.DictReader(f))
    return out


def controlled():
    z=defaultdict(list)
    sent=t.c.examples(1)
    for j in range(10):
        for _,r in t.c.panel(sent,j):
            hide=r["bits"]&4
            row=dict(seed=1,arm="focus",**r)
            for k in t.c.HEADS:
                hit=not(hide and k=="device")
                row[k+"_win"]=r[k]if hit else (r[k]+1)%12
                row[k+"_prob"]=.8 if hit else .04
                row[k+"_gap"]=1. if hit else -1.
            z["items"].append(row)
    t.effects(z,1,"focus")
    assert z["decision"][0]["problem_lead"]==320
    assert sum(r["substantial"]for r in z["effects"])==2
    assert [r["groups"]for r in z["totals"]]==[10]*4+[0]*4+[10]*4+[0]*4


def test():
    assert not sys.flags.optimize
    controlled()
    z=defaultdict(list)
    for k in ("records","runs","items"):
        z[k]=read("headword_"+k)
    grades={(r["seed"],r["arm"]):r for r in read("chapbook_exam")}
    n=len(z["runs"])
    assert len(z["items"])==n*640 and len(z["records"])==n*10
    seen=set()
    for e in z["runs"]:
        k=e["seed"],e["arm"]
        assert k not in seen and k[0]in (1,2,3)and k[1]in t.c.FITS
        seen.add(k)
        assert e["model"]==grades[k]["proof"] and e["verified"]==grades[k]["restored"]
        pages=[r for r in z["records"]if (r["seed"],r["arm"])==k]
        assert sorted(p["j"]for p in pages)==list(range(10))
        assert all(0<=p["maxdiff"]<.001 and p["symbols"]>0 for p in pages)
        assert all(len({r[a]for r in pages})==10 for a in ("inputs","proof"))
        t.effects(z,*k)
    for name in ("totals","effects","decision"):assert z[name]==read("headword_"+name),name
    print("HEADWORD",n,"writers",len(z["items"]),"diagnostic reads",z["decision"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--public",action="store_true",required=True)
    p.parse_args()
    test()
