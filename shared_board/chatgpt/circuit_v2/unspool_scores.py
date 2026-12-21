"""UNSPOOL. Numeric results, one pack for every matched writer in each seed."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unspool
import report


def evidence(h,take):
    t=defaultdict(list)
    for seed in (1,2,3):
        tabs,source=unspool.recalculate(h,seed,take)
        t["sources"].append(source)
        for k,rows in tabs.items():
            t[k].extend(dict(seed=seed,**r) for r in rows)
    return t


def emit():
    t=evidence(report.DATA,lambda p:report.read(p.relative_to(report.DATA)))
    for k,rows in t.items():
        for j in range(0,len(rows),2400):
            report.output("unspool_"+k+"_%02d.csv"%(1+j//2400),rows[j:j+2400])
    print("UNSPOOL",len(t["sources"]),len(t["blocks"]),len(t["episodes"]))


if __name__=="__main__":
    emit()
