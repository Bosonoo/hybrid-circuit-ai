"""Recompute public RUSHES development gates. Requires no original weights."""
from pathlib import Path
from collections import defaultdict
import csv
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import rushes_totals as t

ROOT=Path(__file__).resolve().parent/"metrics"


def read(key):
    rows=[]
    for j,p in enumerate(sorted(ROOT.glob("rushes_"+key+"_[0-9][0-9].csv")),1):
        assert p.stem.endswith("_%02d"%j)
        with p.open(encoding="utf-8-sig",newline="")as f:
            part=[{k:int(v)if len(v)<10 and v.lstrip("-").isdigit()else v for k,v in z.items()}for z in csv.DictReader(f)]
        assert 0<len(part)<=600
        rows.extend(part)
    return rows


def test():
    assert not sys.flags.optimize
    data=defaultdict(list)
    for key in ("check","steps","fits","proofs","runs","items","cases","old"):
        data[key]=read(key)
    checks={a["seed"]:a for a in data["check"]}
    assert set(checks)<={1,2,3}and len(data["check"])==len(checks)
    for x in checks.values():
        assert x["turns"]==3968 and x["serial"]==336 and x["openings"]>0
        assert all(len(x[k])==64 for k in ("digest","original","guest","collect","prior","sensor"))
    held={}
    for x in data["fits"]:
        i,a=x["seed"],x["arm"]
        assert (i,a)not in held and a in t.ARMS[1:]
        assert checks[i]["digest"]==x["checked"] and checks[i]["original"]==x["parent"]
        assert x["params"]==(115713 if a=="gru"else 115329)
        log=t.select(data,"steps",i,a)
        assert [r["step"]for r in log]==list(range(1,111))+list(range(101,1025))
        assert [r["leg"]for r in log]==[0]*110+[1]*924
        assert all(math.isfinite(float(r[k]))and float(r[k])>=0 for k in ("loss","norm","first","drive")for r in log)
        assert float(log[0]["drive"])==0 and float(log[1]["drive"])>0
        assert [dict(v,leg=1)for v in log[100:110]]==log[110:120]
        assert len(x["trained"])==64 and x["initial"]!=x["trained"]
        held[i,a]=x
    assert len(data["steps"])==len(held)*1034
    seen=defaultdict(list)
    for z in data["runs"]:
        i,a=z["seed"],z["arm"]
        assert i in checks and a not in seen[i]and a in t.ARMS
        assert z["prior"]==checks[i]["digest"] and z["parent"]==checks[i]["prior"]
        assert z["device"]=="cpu"and z["steps"]>0 and z["state"]==30143
        assert z["params"]==53310319+384*int(a=="gru")
        if a!="linked":assert z["head"]==held[i,a]["trained"]
        assert all(len(z[k])==64 for k in ("model","file","exam","replay","suffix","before","deck"))
        assert len(t.select(data,"proofs",i,a))==34
        seen[i].append(a)
        t.table(data,i,a)
    n=len(data["runs"])
    assert len(data["proofs"])==34*n and len(data["cases"])==672*n
    assert len(data["items"])==192*n and len(data["old"])==96*n
    for i,arms in sorted(seen.items()):
        assert len({z["deck"]for z in data["runs"]if z["seed"]==i})==1
        if len(arms)==4:t.contrast(data,i)
    for k in ("skills","immediate","summary","swaps","compare","decision"):
        assert data[k]==read(k),k
    print("RUSHES",len(held),len(data["runs"]),data["decision"])


if __name__=="__main__":test()
