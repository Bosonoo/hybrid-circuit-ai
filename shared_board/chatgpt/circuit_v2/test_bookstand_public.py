"""Validate BOOKSTAND receipts and comparisons from published numbers."""
from pathlib import Path
import csv
import re
import sys


def rows(k):
    with (Path(__file__).resolve().parent/"metrics"/("bookstand_"+k+".csv")).open(encoding="utf8")as f:
        return list(csv.DictReader(f))


def key(z):return z["actor"],z["seed"]


def check():
    fits,rows1=rows("fits"),rows("replay")
    assert len({key(z)for z in fits})==len(fits)>0 and len(fits)*24==len(rows1)
    for z in fits:
        q=[v for v in rows1 if key(v)==key(z)]
        assert len(q)==len({v["index"]for v in q})==24 and q[0]["trial"]=="0"
        assert [int(v["case"])for v in q]==list(range(24))
        assert all(int(v["tested"])==96 for v in q)
        assert int(z["ticks"])==2304 and int(z["pieces"])==sum(int(t["pieces"])for t in q)
        assert int(z["parameters"])==sum(int(z[k])for k in ("author","reader","timing","intake","motor","eye","mixture"))
        assert int(z["parameters"])<=int(z["total"]) and int(z["bytes"])>int(z["total"])
        assert int(z["width"])>0 and all(int(v["values"])>int(z["width"]) for v in q)
        assert z["matched_restore"]=="1" and z["build"]!=z["restore"]
        assert float(z["test_time"])>=float(z["load"])>0 and float(z["build_time"])>=float(z["preparation"])>0
        for field in ("policy","assembly","tensor_digest","files","seal","build","restore","events"):
            assert re.fullmatch("[a-f0-9]{64}",z[field])
        for v in q:
            for field in ("initial","draft","prior","after","actions","body","proposed"):
                assert re.fullmatch("[a-f0-9]{64}",v[field])
            assert int(v["count"])<=int(v["pieces"]) and (v["previous"]=="-1")== (z["archived"]=="0")
        assert sum(v["previous"]=="1"for v in q)==int(z["same"])
    print("BOOKSTAND",len(fits),"standalone packages",len(rows1),"implementation matches",
          sum(int(z["same"])for z in fits),"matched historic visits")


if __name__=="__main__":
    assert sys.argv[1:]==["--public"]and not sys.flags.optimize
    check()
