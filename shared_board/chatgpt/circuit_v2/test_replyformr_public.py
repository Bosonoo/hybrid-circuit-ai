"""Recount REPLYFORMR terminal decisions without the language model."""
from collections import defaultdict
import csv
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import replyformr_totals as t

ROOT=Path(__file__).resolve().parent/"metrics"


def table(k):
    result=[]
    for j,p in enumerate(sorted(ROOT.glob(f"replyformr_{k}_[0-9][0-9].csv")),1):
        assert p.stem.endswith("_%02d"%j)
        with p.open(encoding="utf-8-sig",newline="")as f:
            parts=[{k:int(v)if len(v)<10 and v.lstrip("-").isdigit()else v for k,v in z.items()}
                   for z in csv.DictReader(f)]
        assert 0<len(parts)<=1500
        result.extend(parts)
    return result


def test():
    assert not sys.flags.optimize
    data=defaultdict(list)
    for k in ("fits","learning","cases","openings","turns","offered"):data[k]=table(k)
    seeds={z["seed"]for z in data["fits"]}
    assert seeds<={1,2,3}and len(data["learning"])==len(data["fits"])*512
    for i in sorted(seeds):
        fitted={z["mode"]:z for z in data["fits"]if z["seed"]==i}
        assert set(fitted)==set(t.MODES)-{"old","fixed"}
        assert len({z["exposure"]for z in fitted.values()})==1
        assert len({z["course"]for z in fitted.values()})==3
        assert len({z["entry"]for m,z in fitted.items()if m!="gru"})==1
        for a,z in fitted.items():
            assert z["entry"]!=z["trained"]and len(z["fit"])==len(z["repeat"])==64
            assert z["params"]==(12921 if a=="gru"else 12721)
            entries=[v for v in data["learning"]if v["seed"]==i and v["mode"]==a]
            assert [x["step"]for x in entries]==list(range(1,513))
            assert sum(x["n"]for x in entries)==16*z["examples"]
            assert all(0<=x["right"]<=x["n"]and float(x["loss"])>=0 for x in entries)
        t.summarize(data,i)
    assert len(data["fits"])==len(seeds)*5
    compared={(z["seed"],z["parent"])for z in data["cases"]}
    assert all(i in seeds and p in ("linked","twice")for i,p in compared)
    assert len(compared)==len(data["cases"])and len(data["turns"])==len(compared)*480*7
    assert {(r["seed"],r["parent"])for r in data["turns"]}==compared
    for k in ("triples","conditions","decision","old","quadruples"):assert data[k]==table(k)
    print("REPLYFORMR",len(seeds),"seeds",len(compared),"verified arms",
          sum(z["promote"]for z in data["decision"]if z["mode"]=="both"),"passed")


if __name__=="__main__":test()
