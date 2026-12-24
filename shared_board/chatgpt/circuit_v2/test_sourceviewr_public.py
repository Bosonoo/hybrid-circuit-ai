"""SOURCEVIEWR. Rebuild all aggregate gates from the public probe tables."""
from pathlib import Path
from collections import defaultdict
import csv
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from sourceview_totals import ASK,ARMS,tally

ROOT=Path(__file__).resolve().parent/"metrics"


def read(key):
    data=[]
    for i,p in enumerate(sorted(ROOT.glob("sourceviewr_"+key+"_[0-9][0-9].csv")),1):
        assert p.stem.endswith("_%02d"%i)
        with p.open(encoding="utf-8-sig",newline="")as f:
            rows=[{k:int(v)if v.lstrip("-").isdigit()and len(v)<=10 else v
                   for k,v in z.items()}for z in csv.DictReader(f)]
        assert 0<len(rows)<=1000
        data.extend(rows)
    return data


def test():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for k in ("fits","locations","checks","drafts","scores"):t[k]=read(k)
    seeds={r["seed"]for r in t["fits"]}
    assert seeds<={1,2,3}and len(t["fits"])==3*len(seeds)
    for i in sorted(seeds):
        fit={r["mode"]:r for r in t["fits"]if r["seed"]==i}
        assert set(fit)=={"bounded","gru","inspect"}
        assert len({r["settings"]for r in fit.values()})==1
        for k,m in fit.items():
            assert m["plain"]+m["report"]+m["authored"]==m["count"]==3968
            assert m["updates"]==(512 if k=="inspect"else 1984)and float(m["initial"])>0.
            assert m["entry"]!=m["final"]and all(len(m[a])==64 for a in ("final","fit","repeat","practice","trace"))
        fresh=[z for z in t["locations"]if z["seed"]==i]
        assert sorted(z["j"]for z in fresh)==list(range(256))
        assert sum(z["right"]for z in fresh)==fit["inspect"]["located"]
        assert sum(z["right"]for z in fresh if z["order"])==fit["inspect"]["late"]
        assert all(z["order"]==z["j"]%2 for z in fresh)
        exercises=[v for v in read("practice")if v["seed"]==i]
        assert len(exercises)==8 and all(len(v["again"])==64 and v["named"]<=v["ended"]for v in exercises)
        rows=[v for v in read("experience")if v["seed"]==i]
        assert len(rows)==128 and sum(v["assigned"]for v in rows)==fit["inspect"]["authored"]==768
        assert sum(v["failed"]for v in rows)==fit["inspect"]["missed_authored"]
        assert all(v["useful"]<=v["named"]<=6 and v["useful"]+v["failed"]==6 for v in rows)
    panels={(z["seed"],z["panel"])for z in t["checks"]}
    assert len(panels)==len(t["checks"])
    assert all(i in seeds and panel in ("repeat","further")for i,panel in panels)
    assert len(t["drafts"])==4*len(panels)and len(t["scores"])==640*len(panels)
    assert {(r["seed"],r["panel"],r["j"])for r in t["drafts"]}=={(*p,j)for p in panels for j in range(4)}
    for z in t["scores"]:
        assert (z["seed"],z["panel"])in panels and z["mode"]in ARMS and z["question"]in ASK
        assert z["access"]==int(z["route"]==2)
        if z["available"]:
            assert all(0.<=float(z[k])<=1. for k in ("risk","confidence"))
            assert len(z["answer"])==len(z["before"])==64
    for i in sorted(seeds):tally(t,i)
    for k in ("need","groups","decision"):
        assert [{n:str(y)for n,y in x.items()}for x in t[k]]==[{n:str(y)for n,y in x.items()}for x in read(k)]
    def key(row):return tuple(row[k]for k in ("seed","panel","j","delay","question","mode"))
    expected={key(row):row for row in t["scores"]if row["mode"]in ("seek","risk","gru")}
    history=read("cross")
    assert len(history)==len(expected)and set(map(key,history))==set(expected)
    for z in history:
        ref=expected[key(z)]
        assert ref["focus"]==z["picked_now"]and ref["access"]==z["access"]and ref["right"]==z["revised"]
        if not z["access"]:assert not z["changed"]and z["revised"]==z["previous_lens"]
    print("SOURCEVIEWR",len(seeds),"fits",len(panels),"panels",sum(x["selection"]for x in t["decision"]),
         "selection",sum(x["need"]for x in t["decision"]),"need")


if __name__=="__main__":test()
