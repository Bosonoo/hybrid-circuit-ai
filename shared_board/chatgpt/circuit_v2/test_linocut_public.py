"""Audit LINOCUT with the public numerical table and demonstration only."""
from pathlib import Path
from collections import defaultdict
import sys
import re
import math
sys.path.insert(0,str(Path(__file__).resolve().parent))
from linocut_totals import analyse,ARMS
from test_propername_public import table


def items(k):
    for r in table("linocut",k):
        yield {j:float(v)if j in ("least","coverage","precision","worst")else v for j,v in r.items()}


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    t["items"]=list(items("items"))
    seeds=[]
    for v in items("fits"):
        assert v["seed"]not in seeds and v["n"]==7804 and v["ticks"]==320 and v["dimension"]==130
        assert v["study"]=="f8055ab84c647597e65e915c6cd1ecf019e01c07f84b8538cba532e868d8cb56"
        assert all(re.fullmatch("[a-f0-9]{64}",v[k])for k in ("demo","coeff","method","exam","replay","basis"))
        assert v["practice"]==3840 and float(v["ridge"])==.0001
        seeds.append(v["seed"])
        analyse(t,v["seed"])
    assert len(t["items"])==len(seeds)*576
    for k in ("objects","panels","decision"):assert t[k]==list(items(k)),k
    for z in t["items"]:
        assert all(re.fullmatch("[a-f0-9]{64}",z[k])for k in ("stamp","drawing","scene"))
        if z["snapshot"]:assert re.fullmatch("[a-f0-9]{64}",z["snapshot"])
    print("LINOCUT",len(t["items"]),t["decision"])


if __name__=="__main__":
    assert sys.argv[1:]==["--public"]
    check()
