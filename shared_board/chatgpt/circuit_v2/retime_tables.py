"""Check the anonymous RETIME B summary, without private inputs or a model.

Optional --compare compares the published values with twelve stdout objects
(one final object per invocation, any order, in a JSON array). Runtime figures
are run-specific. --record is only for creating a new set in an empty location.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import retime_probe as probe

ARMS = probe.ARMS
STAGES = ("verify","contact","speech")
KEYS = {(seed,k) for seed in (1,2) for k in STAGES}
NAMES = ("proof","counts","checks","cost","arms")
FILES = {n:ROOT/"metrics"/f"retime_b_{n}_001.csv" for n in NAMES}
CODE = {n:hashlib.sha256((ROOT/n).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
        for n in ("retime_probe.py","retime_cases.py","retime_live.py")}


def form(proof):
    return hashlib.sha256(json.dumps(proof,separators=(",",":"),
                                     sort_keys=True).encode()).hexdigest()


def rules(t,kind):
    # Recalculate the four conditions independently of the registered function.
    m = t["selective"]
    a = t["normal"]
    rivals = [t[x] for x in ("normal","site","amount")]
    f = m["conflict_fail"] < min(v["conflict_fail"] for v in rivals)
    p = m["requires_both"] >= max(v["requires_both"] for v in rivals)
    q = (m["complete"] >= a["complete"] and m["return_both"] >= a["return_both"]
         and m["spoiled"]+m["new_negative"] == 0)
    safe = (m["new_unsafe"] == 0 and m["whole"] >= a["whole"]) if kind=="speech" else None
    return dict(fewer_conflicts=f,needed=p,retained=q,no_new_speech_harm=safe,
                development_screen=f and p and q and safe is not False)


def audit(key,proof):
    i,k = key
    assert proof["seed"]==i and proof["stage"]==k
    assert proof["code"] == CODE and proof["deck"]==probe.DECK
    r = proof["result"]
    for value in (proof["archived"],proof["model"]):
        assert re.fullmatch("[a-f0-9]{64}",value)
    if k=="verify":
        assert r=={}
        return
    for x in ("records","openings"):
        assert re.fullmatch("[a-f0-9]{64}",r[x])
    t = r["totals"]
    assert set(t)==set(ARMS) and t["normal"]==t["sham"]
    calls = (1172,680,400,92,40,20) if k=="contact" else (52,28,16,8,4,2)
    for a in ARMS:
        v = t[a]
        assert all(re.fullmatch("[a-z0-9_]+",n) and type(x) is int and x>=0
                   for n,x in v.items())
        assert tuple(v[s] for s in ("probes","positive","absent","cancelled",
                                     "conflict","requires_pairs"))==calls
        assert v["same_bank"]==v["probes"]
        assert v["complete"]<=v["accounts"] and v["requires_both"]<=v["requires_pairs"]
        assert v["correct"]==t["normal"]["correct"]+v["repaired"]-v["spoiled"]
        if k=="speech":
            assert v["correct"]+v["wrong"]+v["unanswered"]==v["positive"]
            assert v["whole"]<=v["complete"]
        else:
            assert v["correct"]==v["active_qualified"]
    assert r["checks"]==rules(t,k)==probe.screen(t,k)


def rows(records):
    by = {}
    for z in records:
        m = z["proof"]
        key = m["seed"],m["stage"]
        assert type(z["replay"]) is bool and z["replay"] not in by.setdefault(key,{})
        audit(key,m)
        assert form(m)==z["digest"]
        by[key][z["replay"]]=z
    assert set(by)==KEYS
    data = dict(proof=[["seed","stage","model","archived","deck","openings","records","digest"]],
                counts=[["seed","stage","arm","name","count"]],
                checks=[["seed","stage","rule","result"]],
                cost=[["seed","stage","replay","seconds","peak_bytes","digest"]],
                arms=[["seed","stage","replay","arm","seconds"]])
    for i,k in sorted(KEYS):
        left,right = by[i,k][False],by[i,k][True]
        p = left["proof"]
        assert p==right["proof"] and p["model"]==by[i,"verify"][False]["proof"]["model"]
        r = p["result"]
        data["proof"].append([i,k,p["model"],p["archived"],p["deck"],
                              r.get("openings","none"),r.get("records","none"),left["digest"]])
        for a,v in sorted(r.get("totals",{}).items()):
            for n,count in sorted(v.items()):
                data["counts"].append([i,k,a,n,count])
        for a,v in sorted(r.get("checks",{}).items()):
            data["checks"].append([i,k,a,"na" if v is None else int(v)])
        for z in (left,right):
            h = int(z["replay"])
            time = z["seconds"]
            assert 0<time<1800 and 0<z["peak_bytes"]<1536*2**20
            data["cost"].append([i,k,h,time,z["peak_bytes"],z["digest"]])
            subtimes = z["branch_seconds"]
            assert set(subtimes)==(set() if k=="verify" else set(ARMS))
            assert sum(subtimes.values())<=time+.001
            for a,v in sorted(subtimes.items()):
                assert math.isfinite(v) and v>=0
                data["arms"].append([i,k,h,a,v])
    return data


def read():
    def values(key):
        with FILES[key].open("r",encoding="ascii",newline="") as f:
            yield from csv.DictReader(f)
    receipts = {}
    for r in values("proof"):
        key = int(r["seed"]),r["stage"]
        assert key not in receipts
        obj = dict(seed=key[0],stage=key[1],deck=r["deck"],model=r["model"],code=CODE,
                   archived=r["archived"],result={})
        if key[1]!="verify":
            obj["result"]=dict(records=r["records"],openings=r["openings"],totals={},checks={})
        receipts[key] = obj
    for r in values("counts"):
        t = receipts[int(r["seed"]),r["stage"]]["result"]["totals"]
        t.setdefault(r["arm"],{})[r["name"]]=int(r["count"])
    for r in values("checks"):
        c = receipts[int(r["seed"]),r["stage"]]["result"]["checks"]
        c[r["rule"]]={"0":False,"1":True,"na":None}[r["result"]]
    logs = {}
    for r in values("cost"):
        key = int(r["seed"]),r["stage"],int(r["replay"])
        logs[key] = dict(proof=receipts[key[:2]],digest=r["digest"],replay=bool(key[2]),
                         seconds=float(r["seconds"]),peak_bytes=int(r["peak_bytes"]),
                         branch_seconds={})
    for r in values("arms"):
        obj = logs[int(r["seed"]),r["stage"],int(r["replay"])]
        obj["branch_seconds"][r["arm"]]=float(r["seconds"])
    return list(logs.values())


def table(v):
    f = io.StringIO(newline="")
    csv.writer(f,lineterminator="\n").writerows(v)
    return f.getvalue().encode("ascii")


def main():
    if not __debug__:
        raise RuntimeError("Use assertions")
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--compare",type=Path)
    mode.add_argument("--record",type=Path)
    args = cli.parse_args()
    assert probe.cases.controls()==(probe.DECK,1172)
    if args.record:
        x = rows(json.loads(args.record.read_bytes()))
        assert not any(p.exists() for p in FILES.values())
        for k in NAMES:
            with FILES[k].open("xb") as f:
                f.write(table(x[k]))
    data = rows(read())
    for k in NAMES:
        assert table(data[k]) == FILES[k].read_bytes()
        print(k,len(data[k])-1,hashlib.sha256(table(data[k])).hexdigest())
    if args.compare:
        fresh = rows(json.loads(args.compare.read_bytes()))
        for k in ("proof","counts","checks"):
            assert fresh[k]==data[k]
    print("Six matching pairs. Seconds and memory are observed costs, outside the proof.")


if __name__=="__main__":
    main()
