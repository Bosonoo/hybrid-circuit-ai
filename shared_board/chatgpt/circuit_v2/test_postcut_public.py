"""Recompute POSTCUT and connect it to the published SECONDPOST controls."""
import sys
from pathlib import Path
from collections import defaultdict
import csv
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import postcut_totals as calc


def table(label):
    for p in sorted((Path(__file__).resolve().parent/"metrics").glob(label+"_*.csv")):
        with p.open(encoding="utf-8-sig",newline="")as f:
            for row in csv.DictReader(f):
                yield {k:int(v)if re.fullmatch("-?[0-9]{1,10}",v)else v for k,v in row.items()}


def test():
    assert not sys.flags.optimize
    sources=list(table("postcut_receipts"))
    t=defaultdict(list)
    t["items"]=list(table("postcut_items"))
    references={(r["seed"],r["arm"]):r for r in table("secondpost_tests")}
    assert len(t["items"])==1728*len(sources)
    for job in sources:
        i=job["seed"]
        assert i in (1,2,3)and references[i,"delayed"]["replay"]==job["original"]
        assert references[i,"examiner"]["replay"]==job["examiner"]
        calc.summarize(t,i)
    for k in ("decision","masks","credit"):assert t[k]==list(table("postcut_"+k))
    prior={(x["seed"],x["panel"],x["arm"]):x for x in table("secondpost_panels")}
    for x in t["masks"]:
        if x["role"]==-1 and x["mask"]in (0,15):
            y=prior[x["seed"],x["panel"],"examiner"if x["mask"]else"delayed"]
            assert all(x[k]==y[k]for k in (*calc.OUT,"right"))
            assert x["complete"]==y["whole"]
    print("POSTCUT",len(t["items"]),len(t["masks"]),t["decision"])


if __name__=="__main__":
    assert sys.argv[1:]==["--public"]
    test()
