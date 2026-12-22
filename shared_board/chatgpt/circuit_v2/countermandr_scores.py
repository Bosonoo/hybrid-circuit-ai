"""COUNTERMANDR. Score each course separately and then compare identical rendered cases."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import countermandr_cases as c
import countermandr_run as run
from countermandr_run import fit,sha,signature
import report

H=report.DATA


def take(p):
    return report.read(p.relative_to(H))


def collect(t,i,k,arm):
    p=fit.folder(H,i,k,arm)
    if not (p/"settings.json").exists():
        return
    cfg=take(p/"settings.json")
    assert cfg==fit.settings(i,k,arm)
    tag=dict(seed=i,arm=k,design=arm)
    t["settings"].append(dict(**{x:v for x,v in cfg.items() if x!="code"},
                    code=signature(cfg["code"]),input=sha(p/"settings.json")))
    if not (p/"trained.json").exists():
        return
    d=fit.check(p,cfg,take)
    t["fits"].append(dict(**tag,**{x:v for x,v in d.items() if x!="trace"},
                    source=sha(p/"trained.json")))
    t["steps"].extend(dict(**tag,**step) for step in d["trace"])
    if not (p/"result.json").exists():
        return
    r=take(p/"result.json")
    assert (r["seed"],r["arm"],r["course"])==(i,k,arm)
    assert r["code"]==run.stamp() and r["trained"]==sha(p/"trained.json")
    assert r["decision"]==run.decision(r["panels"])
    restart="pending"
    if (p/"restart.json").exists():
        assert take(p/"restart.json")==run.receipt(p,r)
        restart=sha(p/"restart.json")
    t["result"].append(dict(**tag,**r["inputs"],**r["decision"],**r["exposure"],code=signature(r["code"]),
             source=sha(p/"result.json"),replay=restart))
    for panel in run.TESTS:
        groups=r["panels"][panel]
        for mode in run.MODES:
            name=dict(**tag,panel=panel,mode=mode)
            body=groups[mode]
            z=body["items"]
            assert body["score"]==run.scorepanel(panel,z,mode)
            if panel==run.PANEL:
                t["groups"].extend(dict(**name,**z0) for z0 in run.groups(z))
            if mode=="rendered" and all(x["exact"] for x in z):
                assert body==groups["direct"]
            title="aside" if panel==run.PANEL else "change" if panel==run.parent.PANEL else "retention"
            t[title].append(dict(**name,**body["score"],proof=signature(z)))
            t[title+"_items"].extend(dict(**name,**u) for u in z)
    return r,restart!="pending",d["past"]


def emit():
    t=defaultdict(list)
    assert c.seal()==fit.LOCK
    receipts={}
    for i in c.SEEDS:
        for k in fit.CONDITIONS:
            a,b=[collect(t,i,k,r) for r in c.ARMS]
            if not (a and b):
                continue
            x,y=a[0],b[0]
            assert x["inputs"]==y["inputs"] and x["exposure"]==y["exposure"] and a[2]==b[2]
            if i not in receipts:
                receipts[i]=fit.audit(H,i)
            assert x["exposure"]==receipts[i]
            for mode in run.MODES:
                pair=run.compare(x["panels"][run.PANEL][mode],y["panels"][run.PANEL][mode])
                t["paired"].append(dict(seed=i,arm=k,mode=mode,verified=int(a[1] and b[1]),
                                   **pair,overall=y["decision"]["overall"],
                                    qualified=int(a[1] and b[1] and pair["primary"] and
                                                 y["decision"]["overall"] and mode=="rendered")))
    for label,rows in t.items():
        for j in range(0,len(rows),1150):
            report.output("countermandr_"+label+"_%02d.csv"%(1+j//1150),rows[j:j+1150])
    print("COUNTERMANDR",len(t["settings"]),len(t["result"]),len(t["paired"]),len(t["aside_items"]))


if __name__=="__main__":
    emit()
