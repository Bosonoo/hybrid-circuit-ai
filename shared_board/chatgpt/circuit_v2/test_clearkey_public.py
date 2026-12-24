"""The withdrawal analysis uses only the original scored visits in public rows."""
import re
import csv
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import clearkey_totals as c


def read(name):
    with (Path(__file__).resolve().parent/"metrics"/("clearkey_"+name+".csv")).open(encoding="utf-8-sig",newline="")as f:
        return [{k:int(v)if re.fullmatch("-?[0-9]{1,10}",v)else v for k,v in r.items()}for r in csv.DictReader(f)]


def check():
    assert not sys.flags.optimize and c.negative()==19
    rows=read("items")
    scores=read("summary")
    seen=set()
    for z in scores:
        key=z["seed"],z["arm"],z["panel"]
        assert key not in seen and key[0]in (1,2,3) and key[1]in c.ARMS and key[2] in ("repeat","further")
        assert z==c.summary(rows,*key)
        seen.add(key)
    assert len(rows)==4*len(seen)>0
    for v in rows:
        assert all(re.fullmatch("[0-9a-f]{64}",v[f])for f in ("snapshot","exam","archive","event","twin","policy","replay"))
        assert v["checks"]==5*v["held"] and sum(v[k] for k in ("entered","lifted"))==v["released"]
    print("CLEARKEY",len(scores),len(rows),sum(q["held"]for q in rows),"held",
          sum(q["pairs"]for q in scores),"fully checked withdrawals and continuations")


if __name__=="__main__":check()
