"""TENOR. Reconstruct all contrasts and verify controls from the numeric tables."""
from pathlib import Path
from collections import defaultdict
import sys
import csv
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tenor_totals as t
ROOT=Path(__file__).resolve().parent/"metrics"


def table(k):
    result=[]
    for j,p in enumerate(sorted(ROOT.glob(f"tenor_{k}_[0-9][0-9].csv")),1):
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
    for k in ("fits","learning","cases","openings","turns"):data[k]=table(k)
    seeds={z["seed"]for z in data["fits"]}
    assert seeds<={1,2,3}and len(data["learning"])==len(data["fits"])*512
    for i in sorted(seeds):
        fitted={z["mode"]:z for z in data["fits"]if z["seed"]==i}
        assert set(fitted)==set(t.ARMS)
        assert len({x["exposure"]for x in fitted.values()})==1
        assert len({x["initial"]for a,x in fitted.items()if a in ("latent","taught","scrambled")})==1
        for a,z in fitted.items():
            assert z["initial"]!=z["trained"]and len(z["fit"])==len(z["repeat"])==64
            assert z["parameters"]=={"gru":12887,"joint":12721}.get(a,12735)
            assert z["inactive"]==(192 if a=="gru"else 0)
            assert z["posts"]==5120 and z["positive"]==3072
            assert z["exposure"]==sum(z[k]for k in ("short","medium","sentence","story","additional"))
            assert bool(z["shuffle"])==(a=="scrambled")
            entries=[v for v in data["learning"]if v["seed"]==i and v["mode"]==a]
            assert [x["step"]for x in entries]==list(range(1,513))
            assert sum(x["n"]for x in entries)==16*z["exposure"]
            assert all(0<=x["right"]<=x["n"]and float(x["loss"])>=0 for x in entries)
            assert all((float(x["scope"])==0)==(a in ("joint","latent"))for x in entries)
        for k in t.RESERVED:
            unique={(x["body"],x["query"])for x in data["openings"]if x["seed"]==i and x["test"]==k}
            assert len(unique)==256
        t.tally(data,i)
    assert len(data["fits"])==len(seeds)*5
    compared={(z["seed"],z["parent"])for z in data["cases"]}
    assert all(i in seeds and p in ("linked","twice")for i,p in compared)
    assert len(compared)==len(data["cases"])and len(data["turns"])==len(compared)*480*7
    assert {(r["seed"],r["parent"])for r in data["turns"]}==compared
    for k in ("summary","conditions","decision","old"):assert data[k]==table(k)
    print("TENOR",len(seeds),"seeds",len(compared),"author panels",
          sum(z["eligible"]for z in data["decision"]),"conditional passes")


if __name__=="__main__":test()
