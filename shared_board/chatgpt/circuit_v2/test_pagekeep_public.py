"""Rebuild the PAGEKEEP decisions using only numerical public rows."""
import csv
from pathlib import Path
from collections import defaultdict
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pagekeep_totals import recount,ARMS


def table(k):
    files=sorted((Path(__file__).resolve().parent/"metrics").glob("pagekeep_"+k+"_*.csv"))
    for f in files:
        with f.open(encoding="utf-8-sig",newline="")as stream:
            for row in csv.DictReader(stream):
                yield {j:int(v)if re.fullmatch("-?[0-9]{1,10}",v)else v for j,v in row.items()}


def check():
    assert not sys.flags.optimize
    bundles={}
    for x in table("bundles"):
        i=x["seed"]
        assert i in (1,2,3) and i not in bundles
        assert x["valve"]==4627 and x["brake"]==279
        assert x["kept"]==17293 and x["vocabulary"]==131 and x["activity"]==30015
        assert x["retained"]==657 and x["links"]==21353
        assert x["policy"]!=x["parent"]and x["writer"]==53194990
        for k in ("pin_switch_fit","pin_switched","pin_device_fit","pin_device_hand","policy","parent"):
            assert re.fullmatch("[a-f0-9]{64}",x[k]),k
        bundles[i]=x
    t=defaultdict(list)
    for k in ("turns","visits","decision"):t[k]=list(table(k))
    seen=set()
    for x in t["decision"]:
        key=x["seed"],x["panel"],x["arm"]
        assert x["seed"]in bundles and key not in seen
        assert x["panel"]in ("repeat","further") and x["arm"]in (*ARMS,"linked","double")
        if x["arm"]in ARMS:assert x["policy"]==bundles[x["seed"]]["policy"]
        if x["arm"]=="linked":assert x["policy"]==bundles[x["seed"]]["parent"]
        seen.add(key)
    assert len(t["visits"])==20*len(seen)and len(t["turns"])==80*len(seen)
    for r in t["turns"]:
        assert -1<=r["target_idx"]<131 and -1<=r["word"]<131
        if r["arm"]in ARMS:
            assert all(0<=float(r[k])<=1 for k in ("gate","peak","write"))
            assert bool(r["retained"])==(r["word"]>=0)
            if r["retained"]:assert re.fullmatch("[a-f0-9]{64}",r["retained"])
        else:assert r["word"]==-1
    recount(t)
    for k in ("outcomes","pairs"):assert t[k]==list(table(k))
    print("PAGEKEEP",len(bundles),"bundles",len(seen),"panels",len(t["turns"]),"turns",
          sum(z["memory"]for z in t["pairs"]),"memory leads",sum(z["full"]for z in t["pairs"]),"full")


if __name__=="__main__":
    assert sys.argv[1:]==["--public"]
    check()
