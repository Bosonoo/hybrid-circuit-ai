"""Recompute public KEYBRAKE development gates. Requires no original weights."""
from pathlib import Path
from collections import defaultdict
import csv
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import keybrake_totals as t

ROOT=Path(__file__).resolve().parent/"metrics"


def read(key):
    rows=[]
    for j,p in enumerate(sorted(ROOT.glob("keybrake_"+key+"_[0-9][0-9].csv")),1):
        assert p.stem.endswith("_%02d"%j)
        with p.open(encoding="utf-8-sig",newline="")as f:
            part=[{k:int(v)if len(v)<10 and v.lstrip("-").isdigit()else v for k,v in z.items()}for z in csv.DictReader(f)]
        assert 0<len(part)<=720
        rows.extend(part)
    return rows


def test():
    assert not sys.flags.optimize
    data=defaultdict(list)
    for k in ("models","turns","runs"):data[k]=read(k)
    lookup={(x["seed"],x["arm"]):x for x in data["models"]}
    assert len(lookup)==len(data["models"])
    assert len(data["turns"])==32*len(data["runs"])
    for x in data["runs"]:
        i,a,p=x["seed"],x["arm"],x["panel"]
        assert i in (1,2,3)and a in t.ARMS and p in t.PANELS
        assert x["compare"]==8*int(a=="original"and p!="reverse")
        assert x["ticks"]>0 and len(x["bundle"])==64 and x["exam"]!=x["replay"]
        assert x["bundle"]==lookup[i,a]["bundle"]
    for z in data["turns"]:
        assert len(z["actions"])==len(z["emission"])==len(z["snapshot"])==64
        assert z["slot"]in ("end","go","job","cut","tool","quiet","new","hello")
        if z["silent"]:
            assert z["raw"]==int(bool(z["active"]or z["extra"]))
            assert z["effect"]==int(any(z[k]for k in ("applied","attempts","typed","submitted")))
    for i in (1,2,3):
        t.validate_further(data,i)
        t.aggregate(data,i)
    for name in ("counts","pairs","comparison","decision"):
        assert data[name]==read(name),name
    print("KEYBRAKE",len(data["models"]),"models",len(data["runs"]),"panels",len(data["turns"]),"turns",data["decision"])


if __name__=="__main__":test()
