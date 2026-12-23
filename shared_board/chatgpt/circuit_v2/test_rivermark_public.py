"""Recount RIVERMARK comparisons from numeric, public evidence. Standard library."""
import csv
import re
import sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import rivermark as r
from rivermark_scores import source,FIELDS,SEAL

BASE=Path(__file__).parent/"metrics"


def rows(part):
    for p in sorted(BASE.glob("rivermark_"+part+"_*.csv")):
        with p.open(encoding="utf-8-sig",newline="")as f:
            for z in csv.DictReader(f):
                yield {k:int(v) if re.fullmatch(r"-?[0-9]{1,8}",v)else v for k,v in z.items()}


def key(q):
    return int(q["seed"]),q["arm"],q["form"]


def main():
    assert not sys.flags.optimize
    items={(*key(x),int(x["j"]),int(x["change"])):x for x in source("items")}
    all_rows={}
    draws=defaultdict(set)
    for z in rows("stories"):
        k=(*key(z),z["j"],z["change"])
        assert items[k]["receipt"]==z["source"] and k not in all_rows
        for name in z.keys()&items[k].keys():assert str(z[name])==items[k][name]
        assert z["concurrent"]==z["short_all"]*z["success"]
        assert z["coherent"]==z["strict"]*z["concurrent"]*z["delayed"]
        assert z["strict"]==int(z["success"] and all(z[j]==1 for j in ("jobs","materials","devices","effects")))
        all_rows[k]=z
        draws[z["seed"]].add(z["draws"])
    assert items and items.keys()==all_rows.keys()and all(len(v)==1 for v in draws.values())
    sets=set()
    for z in rows("groups"):
        k=(*key(z),z["j"])
        assert k not in sets
        sets.add(k)
        group=[all_rows[*k,n]for n in range(4)]
        assert z["distinct"]==len({x["text_hash"]for x in group})
        for n in FIELDS:assert z[n]==all(x[n] for x in group)
    assert len(sets)*4==len(items)
    pairs=set()
    bins=defaultdict(list)
    for z in rows("edges"):
        k=(*key(z),z["j"])
        a,b=z["a"],z["b"]
        assert 0<=a<b<=3 and (*k,a,b)not in pairs
        pairs.add((*k,a,b))
        p,q=all_rows[*k,a],all_rows[*k,b]
        tag="hold" if p["role_id"]==q["role_id"]else ("owner"if p["item_id"]==q["item_id"]else "work")
        assert tag==z["change"]
        assert z["same_text"]==(p["text_hash"]==q["text_hash"])
        for n in FIELDS:assert z[n]==int(bool(p[n]and q[n]))
        bins[*key(z),tag].append(z)
    assert len(pairs)==6*len(sets)
    totals={}
    for z in rows("totals"):
        k=(*key(z),z["change"])
        assert k not in totals
        totals[k]=z
        assert len(bins[k])==z["n"]==48
        for n in (*FIELDS,"same_text"):assert z[n]==sum(b[n]for b in bins[k])
    assert bins.keys()==totals.keys()
    gate={(int(z["seed"]),z["form"]):int(z["passed"])for z in source("comparison")}
    verified=set()
    for z in rows("gates"):
        i,f=z["seed"],z["form"]
        assert (i,f)not in verified and z["original"]==gate[i,f]
        verified.add((i,f))
        for code in ("owner","work"):
            b,a,u=[totals[i,k,f,code]["concurrent"]for k in r.c.ARMS]
            assert z[code]==(a>=24 and a>=max(b,u)+4)
        name_pass=1
        for k in ("instant","delayed"):
            vals=[sum(all_rows[i,s,f,j,d][k] for j in range(24) for d in range(4))for s in r.c.ARMS[:2]]
            name_pass*=int(vals[1]>=vals[0])
        assert name_pass==z["names"]
        assert z["passed"]==z["original"]*z["names"]*z["owner"]*z["work"]
    assert set(gate)==verified
    p=BASE/"rivermark_reading.csv"
    if p.exists():
        trios=defaultdict(set)
        with p.open(encoding="utf-8-sig",newline="")as f:
            for z in csv.DictReader(f):
                group=int(z["group"])
                form,j,d=r.SITES[group]
                assert z["seal"]==SEAL and z["story"]==all_rows[1,z["arm"],form,j,d]["text_hash"]
                assert all(int(z[k])in (0,1,2) for k in r.SCALES)
                assert int(z["total"])==sum(int(z[k])for k in r.SCALES)
                trios[group].add((z["arm"],int(z["blind"])))
        assert len(trios)==6 and all(len(b)==3 and set(a for a,n in b)==set(r.c.ARMS) and
                 set(n for a,n in b)=={0,1,2}for b in trios.values())
    print("verified",len(items),"stories",len(sets),"groups",len(pairs),"edges")


if __name__=="__main__":main()
