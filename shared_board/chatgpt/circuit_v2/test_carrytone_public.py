"""CARRYTONE. Public recount needs standard Python only."""
from collections import defaultdict
from pathlib import Path
import csv
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import math
import carrytone_totals as g
import carrytone_cases as c
import test_damper_public as prior

TABLE=Path(__file__).resolve().parent/"metrics"


def value(v):
    if re.fullmatch("-?[0-9]{1,10}",v):return int(v)
    if re.fullmatch(r"-?[0-9]+[.][0-9]+(?:e[-+]?[0-9]+)?|-?[0-9]+e[-+]?[0-9]+",v):return float(v)
    return v


def read(stem):
    rows=[]
    for j,p in enumerate(sorted(TABLE.glob("carrytone_"+stem+"_[0-9][0-9].csv")),1):
        assert p.name.endswith("_%02d.csv"%j)
        with p.open("r",encoding="utf8",newline="")as f:
            block=[{k:value(v) for k,v in r.items()}for r in csv.DictReader(f)]
        assert 0<len(block)<=700
        rows.extend(block)
    return rows


def test():
    assert not sys.flags.optimize
    rows=defaultdict(list)
    for name in ("study","images","votes","proofs","signals","prefix","checks","adjacent"):
        rows[name]=read(name)
    earlier={(z["seed"],z["kind"],z["arm"]):z for z in prior.read("fits")}
    book=c.check()
    seen=set()
    for z in rows["study"]:
        i=z["seed"]
        assert i in (1,2,3)and i not in seen
        seen.add(i)
        assert z["parameters"]==137507
        lookup={r["row"]:r for r in rows["images"]if r["seed"]==i}
        assert len(lookup)==304
        for j,(style,n,x,b,y,line)in enumerate(book):
            r=lookup[j]
            assert (style,n,x,b,y,len(line))==tuple(r[k]for k in ("style","j","n","span","y","glyphs"))
            if style in ("early","late","change"):assert not r["overlap"]
            if r["exact"]:assert r["input"]==r["plan"]
        fits=[f for f in rows["proofs"]if f["seed"]==i]
        assert len(fits)==len({(f["kind"],f["arm"])for f in fits})==9
        for f in fits:
            old=earlier[i,f["kind"],f["arm"]]
            assert (f["prior"],f["trained"])==(old["fit"],old["param"])
            assert 0<=f["serial"]<1e-4 and 0<=f["check"]<1e-4
        last={}
        for y in rows["prefix"]:
            if i!=y["seed"]:continue
            key=y["kind"],y["arm"],y["row"]
            assert y["piece"]==last.get(key,{}).get("piece",0)+1
            assert 8<=y["input"]<4096 and 0<=y["value"]<=1
            last[key]=y
        assert len(last)==16*9
        for v in rows["votes"]:
            if v["seed"]!=i:continue
            r=lookup[v["row"]]
            assert all(v[k]==r[k]for k in ("style","j","n","span","y","exact","overlap"))
            hope=1/(1+math.exp(v["answer"]-v["silent"])+math.exp(v["story"]-v["silent"]))
            assert abs(hope-v["stop"])<1e-5
            if v["style"]in ("observed","matched"):
                final=last[v["kind"],v["arm"],v["row"]]
                assert final["piece"]==r["pieces"] and abs(final["value"]-v["stop"])<1e-4
        matches={a["row"]:b["row"]for a in lookup.values()for b in lookup.values()
                 if a["y"]==0 and b["y"]==1 and all(a[k]==b[k]for k in ("style","j","n","span"))}
        assert len(matches)==len(set(matches.values()))==152 and sum(r+1==s for r,s in matches.items())==8
        audits=[r for r in rows["checks"]if r["seed"]==i]
        assert len(audits)==3 and {r["arm"]for r in audits}=={"start","drill","notice"}
        for f in audits:
            assert 0<=f["gap"]<1e-4 and f["kind"]=="rc"
            for section,expected in (("signals",sorted(matches)),("adjacent",list(range(0,304,2)))):
                block=[r for r in rows[section]if r["seed"]==i and r["arm"]==f["arm"]]
                assert [r["first"]for r in block]==expected and all(0<=r["gap"]<1e-4 for r in block)
        for v in rows["signals"]:
            if v["seed"]!=i:continue
            assert v["kind"]=="rc"and v["second"]==matches[v["first"]]and 0<=v["gap"]<1e-4
            if v["remaining"]>=0:
                assert abs(v["end"]-v["earlier"]*v["remaining"])<1e-7
                assert v["remaining"]<=1.0001
        g.compute(rows,i)
    for name in ("panels","decisions","attenuation"):assert read(name)==rows[name],name
    print("CARRYTONE",len(seen),"seeds",len(rows["votes"]),"decisions")


if __name__=="__main__":
    assert sys.argv[1:]==["--public"]
    test()
