"""Public independently replayable RELAYTIMER counters. No checkpoints needed."""
from pathlib import Path
from collections import defaultdict
import csv
import math
import sys
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import relaytimer_totals as audit


def rows(key):
    for file in sorted((Path(__file__).parent/"metrics").glob("relaytimer_"+key+"_*.csv")):
        with file.open(encoding="utf-8-sig",newline="")as f:
            for x in csv.DictReader(f):
                yield {k:int(v)if re.fullmatch(r"-?\d{1,10}",v)else v for k,v in x.items()}




def test():
    assert not sys.flags.optimize
    t=defaultdict(list)
    seeds=set()
    for z in rows("seeds"):
        i=z["seed"]
        assert i in (1,2,3)and i not in seeds
        assert z["test"]=="10446b5741b8fdb90e261d9335d88fdb1351550ab76e0a1c156da88df2334a31"
        assert (z["steps"],z["batch"],z["examples"],z["epochs"])==(1440,36,6480,8)
        seeds.add(i)
    models={(z["seed"],z["arm"]):z for z in rows("fits")}
    steps=defaultdict(list)
    for z in rows("updates"):
        k=z["seed"],z["arm"]
        assert z["step"]==len(steps[k])+1 and math.isfinite(float(z["norm"])+float(z["loss"]))
        steps[k].append(z["korder"])
    for (i,a),z in models.items():
        assert z["weights"]==dict(before=21666,fixed=21353,blind=21666,timed=21666,gru=21619)[a]
        assert z["active"]==(34 if a=="gru"else 17292)
        assert len(steps[i,a])==(0 if a=="before"else 1440)
        if a!="before":assert steps[i,a]==steps[i,"fixed"]
    for k in ("calls","items"):t[k]=list(rows(k))
    counts=defaultdict(int)
    for z in t["calls"]:counts[z["seed"],z["arm"]]+=1
    assert len(t["items"])==5856*len(seeds)
    for z in rows("exam"):
        assert z["fit"]==models[z["seed"],"timed"if z["arm"]=="pooled"else z["arm"]]["receipt"]
        assert float(z["tolerance"])<1.e-4
        assert counts.pop((z["seed"],z["arm"]),0)==5856*z["verified"]
    assert not counts
    for i in sorted(seeds):
        assert len({z["problem"]for z in t["items"]if z["seed"]==i})==5856
        audit.score(t,i)
    for k in ("panels","within","decision"):assert list(rows(k))==t[k],k
    for z in t["within"]:
        assert z["shift_n"]>0 and 0<=z["shift_sum"]/z["shift_n"]<=1152
    print("RELAYTIMER",len(models),"models",len(t["calls"]),"decisions",t["decision"])


if __name__=="__main__":
    assert sys.argv[1:]==["--public"]
    test()
