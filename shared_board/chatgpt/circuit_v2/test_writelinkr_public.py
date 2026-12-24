"""Recompute public WRITELINKR development gates. Requires no original weights."""
from pathlib import Path
from collections import defaultdict
import csv
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import writelinkr_totals as t

ROOT=Path(__file__).resolve().parent/"metrics"


def read(key):
    rows=[]
    for j,p in enumerate(sorted(ROOT.glob("writelinkr_"+key+"_[0-9][0-9].csv")),1):
        assert p.stem.endswith("_%02d"%j)
        with p.open(encoding="utf-8-sig",newline="")as f:
            part=[{k:int(v)if len(v)<10 and v.lstrip("-").isdigit()else v for k,v in z.items()}for z in csv.DictReader(f)]
        assert 0<len(part)<=600
        rows.extend(part)
    return rows


def test():
    assert not sys.flags.optimize
    data=defaultdict(list)
    for key in ("check","steps","fits","proofs","runs","items","old"):
        data[key]=read(key)
    checks={a["seed"]:a for a in data["check"]}
    assert set(checks)<={1,2,3}and len(data["check"])==len(checks)
    for x in checks.values():
        assert x["turns"]==3968 and x["serial"]==336 and len(x["bank"])==64 and len(x["settings"])==64
        assert all(len(x[k])==64 for k in ("digest","original","guest","collect","prior","sensor"))
    held={}
    for x in data["fits"]:
        i,a=x["seed"],x["arm"]
        assert (i,a)not in held and a in t.ARMS[1:]
        assert checks[i]["digest"]==x["checked"] and checks[i]["original"]==x["parent"]
        assert x["params"]==(44272 if a=="gru"else 45952)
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
        assert z["prior"]==checks[i]["digest"]and z["parent"]==checks[i]["prior"]
        assert z["settings"]==checks[i]["settings"]and z["bank"]==checks[i]["bank"]
        assert z["steps"]>0 and z["state"]==47523
        assert z["params"]==53267498-1680*int(a=="gru")
        if a!="linked":assert z["head"]==held[i,a]["trained"]
        assert all(len(z[k])==64 for k in ("model","file","exam","replay","before","deck"))
        assert len(t.select(data,"proofs",i,a))==14
        seen[i].append(a)
        t.table(data,i,a)
    n=len(data["runs"])
    assert len(data["proofs"])==14*n and len(data["old"])==96*n
    assert len(data["items"])==144*n+48*sum("twice"in a for a in seen.values())
    import test_writelink_public as old
    orig={k:old.read(k)for k in ("check","fits","runs","panels","items","skills")}
    assert all(q["arm"]!="linked"for q in data["runs"])
    for i,arms in sorted(seen.items()):
        assert len({z["deck"]for z in data["runs"]if z["seed"]==i})==1
    for i in sorted(checks):t.matched(data,orig,i)
    for label in ("panels","skills","contrast","decision","signed","ready"):
        assert data[label]==read(label),label
    print("WRITELINKR",len(held),n,data["decision"])


if __name__=="__main__":test()
