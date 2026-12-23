"""Public independently replayable RELAYTIME counters. No checkpoints needed."""
from pathlib import Path
from collections import defaultdict
import csv
import math
import sys
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import relaytime_totals as audit


def rows(key):
    for file in sorted((Path(__file__).parent/"metrics").glob("relaytime_"+key+"_*.csv")):
        with file.open(encoding="utf-8-sig",newline="")as f:
            for x in csv.DictReader(f):
                yield {k:int(v)if re.fullmatch(r"-?\d{1,10}",v)else v for k,v in x.items()}


def key(r):return (r["actor"],r["seed"])
def check(x):
    assert re.fullmatch("[0-9a-f]{64}",x)


def run():
    assert not sys.flags.optimize
    live=set()
    for r in rows("seeds"):
        assert r["seed"]not in live and r["held"]=="60324dbd7cf25f9f4b86bd7de6f9a68bebb27fba1eefc7155e1d6b91cc508633"
        assert r["questions"]==1632 and r["practice"]==2160
        assert (r["passes"],r["batch"],r["epochs"],r["weights"])==(8,60,12,313)
        assert float(r["penalty"])==.025
        check(r["settings"])
        live.add(r["seed"])
    taken=defaultdict(list)
    for r in rows("steps"):
        z=taken[r["seed"],r["gate"]]
        assert r["step"]==len(z)+1 and 60<=r["passes"]<=480 and math.isfinite(float(r["loss"])+float(r["norm"]))
        z.append(r["order"])
    gates={}
    for r in rows("fits"):
        i,a=r["seed"],r["gate"]
        assert i in live and a in ("timed","blind") and (i,a)not in gates
        assert r["before"]!=r["after"] and len(taken[i,a])==432
        assert taken[i,"timed"]==taken[i,"blind"]
        cycle=[r["d"+str(j)]for j in range(1,9)]
        assert sum(cycle)==2160 and sum(j*x for j,x in enumerate(cycle,1))==r["cycles"]
        assert float(r["derivatives"])<1.e-4
        gates[i,a]=r
    assert set(taken)==set(gates)
    items=defaultdict(list)
    depth=defaultdict(lambda:defaultdict(dict))
    for r in rows("items"):
        group=items[key(r)]
        assert len(group)==r["idx"]
        group.append(r)
    for r in rows("read"):
        group=depth[key(r)][r["idx"]]
        assert r["step"] not in group
        assert 0<=float(r["peak"])<=1 and 0<=float(r["movement"])<=2.0001
        assert 0<=r["top"]<131
        r["movement"]=float(r["movement"])
        group[r["step"]]=r
    clocks=defaultdict(int)
    for r in rows("times"):
        assert r["limit"] in (6,12) and r["size"]==16
        assert float(r["discrepancy"])<1.e-4
        clocks[key(r),r["stage"]]+=r["size"]
    panels=[]
    decisions=[]
    complete=set()
    for path in rows("paths"):
        k=path["author"],path["seed"]
        a,i=k
        check(path["config"])
        assert gates[i,"timed"]["restore"] and gates[i,"blind"]["restore"]
        if not path["exam"]:continue
        assert k not in complete
        complete.add(k)
        assert path["verified"]==int(bool(path["replay"]))
        assert clocks[k,"exam"]==1632 and clocks[k,"replay"]==1632*path["verified"]
        gru=a=="bareequalres"
        assert path["first"]==960 and path["second"]==960*(not gru)
        raw=items[k]
        assert len(raw)==1632==len(set(x["question"]for x in raw))
        shift=audit.assign(raw,i)
        for j,x in enumerate(raw):
            assert x["peer"]==shift[j] and shift[j]!=j and x["panel"]==raw[x["peer"]]["panel"]
            series=depth[k][j]
            assert sorted(series)==list(range(1,2 if gru else 9))
            for d,y in series.items():
                correct=y["ask"]if x["panel"]=="absent" else int(y["response"]==(x["target"]or x["bare"]))
                assert correct==y["ok"]
                assert y["same"]==int(y["response"]==x["bare"])
                assert y["quiet"]<=y["end"]
            if not gru:
                for arm,field in (("timed","halt"),("blind","unasked")):
                    assert all(0<=float(r[field])<=1 for r in series.values())
                    assert x[arm]==next((d for d in range(1,8)if float(series[d][field])>=.5),8)
        d,e=audit.reduce(a,i,raw,depth[k],path["verified"])
        panels.extend(d)
        decisions.extend(e)
    assert complete==set(items)==set(depth)
    assert list(rows("panels"))==panels and list(rows("decision"))==decisions
    print("RELAYTIME",len(gates),"stop fits",len(complete),"evaluations",
          sum(map(len,items.values())),"requests",len(decisions),"schedule records")


if __name__=="__main__":run()
