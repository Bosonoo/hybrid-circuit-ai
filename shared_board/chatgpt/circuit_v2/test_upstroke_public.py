"""Recount UPSTROKE geometry using the exported offsets. Standard library only."""
from pathlib import Path
import csv
import sys
import argparse
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_patchcord_public import ROOT


def load(label):
    for i,p in enumerate(sorted(ROOT.glob("upstroke_"+label+"_*.csv")),1):
        assert p.name.endswith("_%02d.csv"%i)
        with p.open(encoding="utf8",newline="") as f:
            yield from csv.DictReader(f)


def verify():
    seen={}
    groups=defaultdict(list)
    pc={}
    for p in sorted(ROOT.glob("patchcord_trials_*.csv")):
        with p.open(encoding="utf8",newline="") as f:
            for r in csv.DictReader(f):
                pc[tuple(r[k] for k in ("writer","seed","mode","panel","j","y"))]=r
    for r in load("trials"):
        key=tuple(r[k] for k in ("writer","seed","mode","panel","j","y"))
        assert key not in seen and int(r["edge"])>=1 and int(r["y"])<2
        seen[key]=r
        if key in pc:
            other=pc[key]
            assert other["moves"]==r["moves"] and other["before_press"]==r["edge"]
            if other["probe"]=="1":
                assert r["observed"]==other["unguarded"]
        groups[key[:3]].append(r)
        gap=float(r["gap"])
        x,y=float(r["clearance_x"]),float(r["clearance_y"])
        assert gap==min(x,y) and ((x==y==-1.) or (0<=x<=67 and 0<=y<=22))
        assert int(r["impossible"])==(gap>6.001)
        assert int(r["stationary"])==int(r["contact"])==(gap>=0)
        assert int(r["disabled"])==int(r["before"])==0
        if gap>6.001:
            assert int(r["extremes"])==4
        elif gap<5.999:
            assert int(r["extremes"])<4
    count=0
    for b in load("summary"):
        k=tuple(b[z] for z in ("writer","seed","mode"))
        rows=groups.pop(k,[])
        count+=len(rows)
        assert len(rows)==int(b["presses"])==int(b["eligible"])-int(b["missed"])
        assert float(b["minimum"])==min((float(r["gap"]) for r in rows),default=-1.)
        for j in ("impossible","contact","stationary","extremes","disabled","before","replayed"):
            assert int(b[j])==sum(int(z[j]) for z in rows)
        assert int(b["predicted"])==int(bool(rows) and int(b["impossible"])*100>95*len(rows))
        assert int(b["same"])==sum(z["same_next"]=="1" for z in rows)
        assert int(b["committed"])==sum(z["observed"]=="1" for z in rows)
        assert int(b["probes"])==sum(z["observed"]!="-1" for z in rows)
        print("UPSTROKE",*k,b["blocks"],b["eligible"],b["presses"],b["impossible"],
             round(float(b["minimum"]),4),b["same"],b["probes"],b["committed"])
    assert count and not groups
    print("Checked",count,"first pressures",len(set(pc)&set(seen)),"joined")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--public",required=True,action="store_true")
    cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions")
    verify()
