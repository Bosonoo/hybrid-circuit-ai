"""Recompute public CUSTODY development gates. Requires no original weights."""
from pathlib import Path
from collections import defaultdict
import csv
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import custody_totals as t

ROOT=Path(__file__).resolve().parent/"metrics"


def read(key):
    rows=[]
    for j,p in enumerate(sorted(ROOT.glob("custody_"+key+"_[0-9][0-9].csv")),1):
        assert p.stem.endswith("_%02d"%j)
        with p.open(encoding="utf-8-sig",newline="")as f:
            part=[{k:int(v)if len(v)<10 and v.lstrip("-").isdigit()else v for k,v in z.items()}for z in csv.DictReader(f)]
        assert 0<len(part)<=720
        rows.extend(part)
    return rows


def test():
    assert not sys.flags.optimize
    data=defaultdict(list)
    for k in ("maps","authors","receipts","tests","jobs","old","stories"):
        data[k]=read(k)
    ids=[r["seed"]for r in data["tests"]]
    assert len(set(ids))==len(ids)and set(ids)<={1,2,3}
    donors={(r["seed"],r["arm"]):r for r in data["maps"]}
    assert len(donors)==len(data["maps"]) and set(ids)<={i for i,_ in donors}
    for (i,a),v in donors.items():
        assert 1<=i<=3 and a in t.ARMS[1:]
        assert float(v["neutral"])<1e-5 and 0<=float(v["serial"])<.001
        assert v["steps"]==1024 and v["count"]==(658 if a=="gru"else 674)
        assert v["size"]==2601 and v["overlap"]==0 and v["groups"]==1024
        assert all(len(v[k])==64 for k in ("checksum","held","practice","coordinate","first","restored","fit","confirm"))
    updates=read("updates")
    assert len(updates)==1024*len(donors)
    for i,a in donors:
        items=[v for v in updates if v["seed"]==i and v["arm"]==a]
        assert [v["step"]for v in items]==list(range(1,1025))
        assert float(items[0]["norm"])>0
        assert all(v["repeat"]==(101<=v["step"]<=110)and
                   abs(float(v["mse"])+.001*float(v["penalty"])-float(v["loss"]))<1e-6 and
                   math.isfinite(float(v["norm"]))for v in items)
    for i in {i for i,_ in donors}:
        assert set(a for j,a in donors if i==j)==set(t.ARMS[1:])
    for k,n in (("authors",1),("receipts",90),("jobs",960),("old",96),("stories",24)):
        assert len(data[k])==n*len(ids)*len(t.ARMS)
    for i in ids:
        for a in t.ARMS:
            one,=t.choose(data,"authors",i,a)
            assert (a=="linked")==(one["global_id"]==one["parent"])
            assert len({r["batch"]for r in t.choose(data,"receipts",i,a)})==90
            assert len({(r["task"],r["j"])for r in t.choose(data,"old",i,a)})==96
            jobs=t.choose(data,"jobs",i,a)
            assert len({(r["panel"],r["j"],r["d"])for r in jobs})==960
            assert all(0<=r["j"]<24 and 0<=r["d"]<4 and r["exact"]<=r["ended"]and
                       r["exact"]+r["empty"]<=1 and len(r["given"])==64 for r in jobs)
            expected={(z["panel"],z["j"],z["d"]):z["target"]for z in jobs}
            for p,q in t.PAIRS.items():
                for j in range(24):
                    for d in range(4):
                        assert expected[p,j,d]!=expected[q,j,d^2]
            for z in t.choose(data,"stories",i,a):
                assert z["complete"]==math.prod(z[k]for k in ("structure","event","right","role","tool","signal"))
                assert z["event"]==z["triple"]*z["any_stem"] and len(z["fingerprint"])==64
        t.combine(data,i)
    for name in ("panels","pairs","writing","skills","effects","decision"):
        assert data[name]==read(name),name
    for x in read("repeat"):
        assert x["seed"]in ids and x["count"]==90
    print("CUSTODY",len(donors),"gate checks",len(data["jobs"]),"questions",len(data["stories"]),"stories",data["decision"])


if __name__=="__main__":test()
