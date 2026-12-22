"""Numeric outcomes and verified source chain for the frozen writing transfer."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import deskbrief as d


def compact(bits):
    assert all(z in (0,1) for z in bits) and len(bits) in (48,4)
    return sum(x<<j for j,x in enumerate(bits))


def audit(t,h,a,i,k,part,get):
    p=d.folder(h,a,i,k,part)
    if not (p/"settings.json").exists():
        return
    roots=d.parents(h,a,i,k,part)
    root_paths=[d.r.folder(h,a,i,k),d.revised.folder(h,a,i,k),d.fore.folder(h,a,i,"open")]
    if part=="desk":
        root_paths.append(h/("v2authorsdesk"+a+str(i)))
    for folder in root_paths:
        assert get(folder/"restart.json")["result"]==d.digest(folder/"result.json")
    cfg=get(p/"settings.json")
    assert cfg==d.setup(a,i,k,part,roots)
    tag=dict(actor=a,seed=i,reader=k,task=part)
    t["inputs"].append(dict(**tag,**roots|dict(mouse=roots.get("mouse","none")),
         checkpoint=d.signature(cfg),script=d.signature(cfg["code"])))
    if not (p/"result.json").exists():
        return
    x=get(p/"result.json")
    assert x["setup"]==d.signature(cfg)
    y=x["summary"]
    assert set(y)==set(d.MODES)
    n=48 if part=="paper" else 4
    assert len(x["images"])==n and all(len(z)==5 for z in x["images"])
    assert x["decision"]==(d.passed(y) if part=="paper" else -1)
    restored=int((p/"restart.json").exists())
    if restored:
        assert get(p/"restart.json")==dict(verified=1,result=d.digest(p/"result.json"))
    t["images"].append(dict(**tag,restored=restored,n=n,
        valid=sum(b["valid"] for row in x["images"] for b in row),
        exact=sum(b["exact"] for row in x["images"] for b in row),
        captures=d.signature(x["images"]),evidence=d.digest(p/"result.json"),passed=x["decision"]))
    for m in d.MODES:
        z=y[m]
        w=z["rows"]
        assert all(len(col)==n for col in w.values())
        assert w["all3"]==[int(all(w[k+"_hit"][j] for k in d.ROLES)) for j in range(n)]
        assert z["counts"]=={field:sum(col) for field,col in w.items()}
        for role in d.ROLES:
            for j,v in enumerate(w[role+"_hit"]):
                before=y["joint"]["rows"][role+"_hit"][j]
                assert w[role+"_repair"][j]==v*(1-before)
                assert w[role+"_spoil"][j]==before*(1-v)
        prefix=dict(**tag,arm=m,n=n,restarted=restored)
        t["summary"].append(dict(**prefix,**z["counts"]))
        t["bits"].append(dict(**prefix,verification=z["proof"],**{k:compact(v) for k,v in w.items()}))


def emit():
    t=defaultdict(list)
    for i in (1,2,3):
        for a in d.r.c.GROUPS:
            for k in d.r.c.READERS if a=="barebriefbase" else ("local",):
                for part in d.DIAGNOSTICS:
                    audit(t,report.DATA,a,i,k,part,lambda q:report.read(q.relative_to(report.DATA)))
    for key,rows in t.items():
        report.output("deskbrief_"+key+".csv",rows)
    print("DESKBRIEF",len(t["inputs"]),len(t["summary"]),sum(x["restored"] for x in t["images"]))


if __name__=="__main__":
    emit()
