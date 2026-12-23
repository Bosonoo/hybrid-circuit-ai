"""Reconstruct the truth table separately from the public success and rival bits."""
from collections import Counter
import csv
from itertools import product
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import crosslight_scores as g


def read(tag):
    return [r for p in sorted(Path(__file__).parent.glob("metrics/"+tag+".csv"))
            for r in csv.DictReader(p.open(encoding="utf-8-sig",newline=""))]


def main():
    assert not sys.flags.optimize
    count=Counter(g.classify("".join(t))for t in product("01x",repeat=4))
    assert count==dict(fixed=2,device=2,ownership=2,joint=2,mixed=8,missing=65)
    a,b=g.derive()
    assert a and b
    for name,logs in (("crosslight_items_*",a),("crosslight_totals",b)):
        assert read(name)==[{k:str(v)for k,v in row.items()} for row in logs]
    for z in g.source("summary"):
        for key in g.QUERIES:
            row,=[r for r in b if r["query"]==key and all(str(r[k])==z[k] for k in ("seed","form","arm"))]
            assert int(z["answer_"+key])==row["individual"]
            assert int(z["all_answer_"+key])==row["exact"]
    for r in a:
        w=r["pattern"][1:]
        if "x" in w:continue
        assert (w==w[2:]+w[:2])==(r["kind"]in ("device","fixed"))
        assert (w==w[::-1])==(r["kind"]in ("joint","fixed"))
        assert (w==w[1]+w[0]+w[3]+w[2])==(r["kind"]in ("ownership","fixed"))
    print("verified patterns",len(a),"summaries",len(b))


if __name__=="__main__":main()
