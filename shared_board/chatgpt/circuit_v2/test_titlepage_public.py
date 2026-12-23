"""Recount signed paired differences, nominal heads and entry conditions."""
import argparse
from collections import defaultdict
import csv
import re
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import titlepage_totals as t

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
    # Opposite replacements reverse every preference in this positive control.
    # Tied same-answer controls block the path claim in the negative case.
    z=defaultdict(list)
    for f in ("common","far"):
        for j in range(12):
            for d in range(4):
                key=dict(seed=1,arm="plain",form=f,j=j,d=d,held=int(j>=10))
                z["observed"].append(dict(**key,actor=1,tool=1,pair=1,effect=0,name_head=1,
                    tool_head=1,place_head=1,intent_head=1,name_pref=1,tool_pref=1,name_margin=1,tool_margin=1))
                for kind,k in t.CHANGES.items():
                    for mod in t.MODES:
                        win=int(mod!="opposite")
                        z["choices"].append(dict(**key,kind=kind,change=k,mode=mod,win=win,
                           correct=d,alternative=d^k,before=1,context=0,margin=2*win-1,tie=0,
                           top=win,rank=2-win,peers=1,allowed_rank=2-win,allowed_top=win,
                           legal=1,rival_legal=1,prob=.2,stop=.1,idle=.1,out=.2,rival=.1,counter=.1,absent=0))
    t.scored(z,1,"plain")
    assert z["decision"][-1]["path"]==1
    for r in z["choices"]:
        if r["mode"]=="same" and r["kind"]=="person"and r["j"]<10:
            r.update(win=0,tie=1,margin=0)
    t.scored(z,1,"plain")
    assert z["decision"][-1]["path"]==0


def test():
    assert not sys.flags.optimize
    controlled()
    z=defaultdict(list)
    for k in ("sheets","runs","choices","observed"):
        z[k]=read("titlepage_"+k)
    papers={(r["seed"],r["arm"],r["form"],r["j"],r["d"]):r for r in read("chapbook_items")}
    grades={(r["seed"],r["arm"]):r for r in read("chapbook_exam")}
    seen=set()
    n=len(z["runs"])
    assert len(z["choices"])==n*1728 and len(z["observed"])==96*n and len(z["sheets"])==24*n
    for r in z["observed"]:
        item=papers[r["seed"],r["arm"],r["form"],r["j"],r["d"]]
        assert all(item[k]==r[k]for k in ("pair","effect","tool","actor","receipt"))
    for e in z["runs"]:
        k=e["seed"],e["arm"]
        assert k not in seen and k[0]in (1,2,3)and k[1]in t.ARMS
        seen.add(k)
        assert e["model"]==grades[k]["proof"] and e["verified"]==grades[k]["restored"]
        pages=[r for r in z["sheets"]if (r["seed"],r["arm"])==k]
        assert len({(p["form"],p["j"])for p in pages})==len(pages)==24
        assert all(p["error"]<.0002 and p["drift"]<.0001 for p in pages)
        t.scored(z,*k)
    for name in ("heads","totals","test","decision"):assert z[name]==read("titlepage_"+name),name
    print("TITLEPAGE",n,"writers",len(z["choices"]),"interventions including controls",z["decision"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--public",action="store_true",required=True)
    p.parse_args()
    test()
