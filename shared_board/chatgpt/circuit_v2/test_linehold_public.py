"""Recompute public LINEHOLD development gates. Requires no original weights."""
from pathlib import Path
from collections import defaultdict
import csv
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import linehold_totals as t

ROOT=Path(__file__).resolve().parent/"metrics"


def read(key):
    rows=[]
    for j,p in enumerate(sorted(ROOT.glob("linehold_"+key+"_[0-9][0-9].csv")),1):
        assert p.stem.endswith("_%02d"%j)
        with p.open(encoding="utf-8-sig",newline="")as f:
            part=[{k:int(v)if len(v)<10 and v.lstrip("-").isdigit()else v for k,v in z.items()}for z in csv.DictReader(f)]
        assert 0<len(part)<=720
        rows.extend(part)
    return rows


def test():
    assert not sys.flags.optimize
    data=defaultdict(list)
    for k in ("turns","runs"):data[k]=read(k)
    key=lambda v:(v["seed"],v["intake"],v["panel"])
    groups={key(v)for v in data["runs"]}
    assert len(groups)==len(data["runs"])and len(data["turns"])==64*len(groups)
    assert groups==set(map(key,data["turns"]))
    for z in data["runs"]:
        i,a,p=key(z)
        assert i in (1,2,3)and a in t.ARMS and p in t.PANELS
        assert z["ticks"]>0 and z["exam"]!=z["replay"] and len(z["policy"])==64
        assert len(z["method"])>=32
    for z in data["turns"]:
        assert z["arm"]in ("prior","revised")and 0<=z["turn"]<4 and 12<=z["case"]<20
        assert len(z["actions"])==len(z["whole"])==len(z["fresh"])==len(z["snapshot"])==64
        if z["silent"]:
            assert z["raw"]==int(bool(z["active"]or z["extra"]))
            assert z["effect"]==int(any(z[k]for k in ("applied","attempts","typed","submitted")))
    for i in (1,2,3):
        for a in t.ARMS:t.total(data,i,a)
    for name in ("pairs","panels","contact","effect","decision"):
        assert data[name]==read(name),name
    print("LINEHOLD",len(groups),"panels",len(data["turns"]),"turns",data["decision"])


if __name__=="__main__":test()
