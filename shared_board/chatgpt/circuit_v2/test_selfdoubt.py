"""Synthetic decision contrasts and optional public replay. No checkpoint required."""
from pathlib import Path
import sys
import csv
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from selfdoubt_cases import CHANGES,PHASES,summarize


def test():
    rows=[]
    for j in range(12):
        for phase in PHASES:
            for d in (0,1):
                y=dict(j=j,draw=d,phase=phase,different=1,aside=1,exists=1,active=1,forced=1,
                       own=1,deny=1-d,strict=d,request=d,peak=.92-.11*d,entropy=1.+d,mismatch=.4)
                y.update({k:(1-d if k in ("distribution","both") else d) for k in CHANGES})
                rows.append(y)
    def probe(records,arm):
        return next(x for x in summarize(records)["summary"] if x["subset"] and x["phase"]=="write"
                    and x["arm"]==arm)
    w=probe(rows,"distribution")
    assert w["changed"]==24 and w["loss10"]==120 and w["confidence"] and w["less"]==12
    assert w["mismatch2"]==12 and w["peak2"]==w["entropy2"]==24
    assert not probe(rows,"agreement")["agreement"]
    for row in rows:
        row["different"]=int(row["j"]<3)
    assert not probe(rows,"distribution")["confidence"]
    rows[0]["sham"]=1
    try:
        summarize(rows)
    except AssertionError:
        pass
    else:
        raise AssertionError("Inconsistent replay")
    print("SELFDOUBT synthetic controls, ties, ineligible pairs and sham OK")


def public(root):
    def csvs(kind):
        for name in sorted(root.glob("selfdoubt_"+kind+"_*.csv")):
            with name.open(encoding="utf-8-sig",newline="") as f:
                yield from csv.DictReader(f)
    groups=defaultdict(list)
    for x in csvs("items"):
        key=tuple(x.pop(k) for k in ("actor","seed","verified"))
        row={k:(v if k=="phase" else int(v) if v.lstrip("-").isdigit() else float(v)) for k,v in x.items()}
        groups[key].append(row)
    assert groups
    for name in ("pairs","summary"):
        original=list(csvs(name))
        predicted=[]
        for k,v in groups.items():
            for x in summarize(v)[name]:
                predicted.append(dict(actor=k[0],seed=k[1],verified=k[2],**{a:str(b) for a,b in x.items()}))
        assert original==predicted
        print(name,len(original),"verified")


if __name__=="__main__":
    test()
    if "--public" in sys.argv:
        public(Path(__file__).resolve().parent/"metrics")
