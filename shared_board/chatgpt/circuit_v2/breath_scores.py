"""Differentiate instruction effects from merely fluent continuation."""
import math
from pathlib import Path
import re
from statistics import median
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from breath_cases import FROZEN,PANELS,N,STAGES
import report


def group(run,rows):
    target={(i,p,n,t) for i in range(N) for p in PANELS for n in (0,*STAGES)
            for t in (["word","stop"] if n else ["initial"])}
    assert len(rows)==len(target)
    data={}
    for r in rows:
        k=(r["topic"],r["panel"],r["stage"],r["at"])
        target.remove(k)
        l,s=r["long"],r["short"]
        assert 0<l<1 and 0<s<1 and r["duplicate"]<1e-4 and 0<=r["tv"]<=1.00000001
        assert r["tv"]+1e-10>=abs(s-l)
        assert abs(math.log(s/(1-s))-math.log(l/(1-l))-r["delta"])<1.e-6
        assert (r["stage"]<=r["words"]<=r["stage"]+90
                and r["tokens"]>=int(r["stage"]>0))
        data[k]=r
    assert not target
    for i in range(N):
        for p in PANELS:
            previous=0
            for n in STAGES:
                a,b=[data[i,p,n,t] for t in ("word","stop")]
                assert a["words"]==b["words"] and previous<a["tokens"]<b["tokens"]
                assert a["tokens"]==data[i,"plain",n,"word"]["tokens"]
                assert b["tokens"]==data[i,"plain",n,"stop"]["tokens"]
                previous=b["tokens"]
    panels=[]
    checks=[]
    for p in PANELS:
        key=[]
        for n in (0,*STAGES):
            for t in (["word","stop"] if n else ["initial"]):
                section=[data[i,p,n,t] for i in range(N)]
                delta=median(x["delta"] for x in section)
                pos=sum(x["delta"]>0 for x in section)
                rec=dict(run=run,panel=p,stage=n,site=t,n=N,
                         words=median(x["words"] for x in section),positive=pos,
                         median_delta=delta,median_tv=median(x["tv"] for x in section),
                         long=median(x["long"] for x in section),short=median(x["short"] for x in section),
                         max_duplicate=max(x["duplicate"] for x in section))
                panels.append(rec)
                if n in (90,500) and t=="stop":
                    key.append((n,rec))
        checks.append(dict(run=run,panel=p,**{k+str(n):v[k] for n,v in key for k in ("positive","median_delta")},
                           sustained=all(v["positive"]>=10 and v["median_delta"]>=math.log(2) for n,v in key)))
    return panels,checks


def emit():
    all_panels=[]
    decisions=[]
    for p in sorted(report.DATA.glob("v2workspace*/breath_*.json")):
        doc=report.read(p.relative_to(report.DATA))
        run=doc["run"]
        assert re.fullmatch("[a-z]+(?:base|wide|large)[123]",run)
        assert p.name=="breath_"+run+".json" and doc["cases"]==FROZEN
        assert doc["forced"] and doc["updates"]==0 and not doc["device"]
        m=report.read(p.with_name(run+".json").relative_to(report.DATA))
        assert m["progress"][-1]["kind"]=="finished"
        assert doc["weights"]==m["progress"][-1]["sha256"]
        a,b=group(run,doc["results"])
        all_panels.extend(a)
        decisions.extend(b)
    if decisions:
        report.output("books_breath.csv",all_panels)
        report.output("books_breath_decision.csv",decisions)
    print(len(decisions),"within-answer panels,",sum(d["sustained"] for d in decisions),"met both length controls")


if __name__=="__main__":
    emit()
