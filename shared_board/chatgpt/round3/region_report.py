"""R3TR. Validate paired evidence for position-dependent currents."""
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from trail_report import assemble,bootstrap,export,read,RESULTS,N,DRAWS

SALT=(346087,787241)
ORD=(137861,930803)
CODE="R3TR"


def assessment(folder):
    former={}
    new={}
    labels={}
    rows=[]
    values={}
    for s,a in product("123","CG"):
        old=read(RESULTS/"R3T"/(a+"PE"+s+"_test.json"))
        for q in old["panels"]:
            cell=tuple(q[k] for k in ("salt","depth","fresh","echo"))
            assert former.setdefault(cell,q["test"])==q["test"]
        compare=[]
        for m in ("PE","PB"):
            tag=a+m+s
            fit=read(folder/(tag+"_fit.json"))
            test=read(folder/(tag+"_test.json"))
            compare.append(tuple(fit[k] for k in ("practice","first","last","body","parameters","initial")))
            assert fit["body"]==read(RESULTS/"R3T"/(a+"PE"+s+"_fit.json"))["body"]
            for x in test["panels"]:
                cell=tuple(x[k] for k in ("salt","depth","fresh","echo"))
                assert new.setdefault(cell,x["test"])==x["test"]
                if x["fresh"]!=2:
                    assert former[cell]==x["test"]
            assert tuple(q["salt"] for q in test["order"])==ORD
            for p in test["order"]:
                salt=p["salt"]
                assert labels.setdefault(salt,p["test"])==p["test"]
                assert len(p["correct"])==2*N and len(p["changed"])==N
                assert set(p["correct"]+p["changed"])<={"0","1"}
                per=np.array(list(p["correct"]),int).reshape(2,N)
                sw=np.array(list(p["changed"]),int)
                both=per.min(0)
                assert (both<=sw).all()
                values[tag,salt]=dict(individual=per.mean(0),both=both,changed=sw)
        assert compare[0]==compare[1]
    assert len(former)==32 and len(new)==48 and len(set(new.values()))==len(new)
    assert len(set(labels.values()))==2
    for s,a,salt in product("123","CG",ORD):
        x=values[a+"PE"+s,salt]
        y=values[a+"PB"+s,salt]
        all_stats=dict(**x,control=y["both"],control_hits=y["individual"],
                       control_change=y["changed"],gain=x["both"]-y["both"])
        sampler=np.random.default_rng([126541,salt])
        point,ci=bootstrap(all_stats,sampler.multinomial(N,np.full(N,1/N),size=DRAWS))
        bounds={key+suffix:interval[i] for key,interval in ci.items()
                for i,suffix in enumerate(["_lo","_hi"])}
        rows.append(dict(family=a,seed=s,salt=salt,**point,**bounds,
                         passed=int(point["both"]>=85 and point["gain"]>=40)))
    return rows


def report():
    folder=RESULTS/CODE
    order=assessment(folder)
    cells=list(product(SALT,(1,2,4,8),(2,),(False,True)))
    overall=[]
    intervals={}
    estimates=[]
    for m in ("PE","PB"):
        rows,payload,contrasts=assemble(CODE,suffix=m,updates=3600,extra=cells)
        overall.extend(rows)
        intervals[m]=payload
        estimates.extend(dict(arm=m,**q) for q in contrasts)
        for a,f in product("CG",range(3)):
            group=[q for q in rows if q["family"]==a and q["fresh"]==f]
            print(a,m,f,len(group),sum(q["passed"] for q in group),min(q["both8"] for q in group))
    export(folder/"per_panel.csv",overall)
    export(folder/"contrasts.csv",estimates)
    export(folder/"order.csv",order)
    (folder/"intervals.json").write_text(json.dumps(intervals,sort_keys=True,separators=(",",":")),
                                           encoding="utf8",newline="\n")
    print("order",sum(z["passed"] for z in order),"/",len(order))


if __name__=="__main__":
    report()
