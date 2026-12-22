"""UNDERLINER. Matched role and role-reversed pairs with reader-only transfer."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from underline_scores import pairs
import report
from underliner_run import c,u,folder,digest,spec,signature,both,decision


def audit(t,h,a,i,k,get):
    p=folder(h,a,i,k)
    if not (p/"settings.json").is_file():
        return
    s=u.folder(h,a,i,k)
    original=get(s/"settings.json")
    cfg=get(p/"settings.json")
    assert cfg==spec(original,s)
    name=dict(actor=a,seed=i,reader=k)
    t["settings"].append(dict(**name,prior=cfg["old_fit"],lock=cfg["revision"],
           setup=signature(cfg),script=signature(cfg["program"]),start=cfg["initial"],
           changed=cfg["changed"],rate=cfg["rate"],clip=cfg["clip"],steps=cfg["steps"],
           weights=cfg["weights"],memory=cfg["contacts"],batch=cfg["batch"],schedule=cfg["schedule"]))
    for arm in c.ROUTES[1:]:
        q=p/arm
        if (q/"spell.json").exists():
            item=get(q/"spell.json")
            assert item["settings"]==signature(cfg) and item["mode"]=="spell"
            assert item["file"]==digest(q/"spell.pt")
            assert item["samples"][-1]["step"]==cfg["steps"]
            for x in item["samples"]:
                t["fit"].append(dict(**name,arm=arm,**x,seconds=item["seconds"],receipt=item["file"]))
    if not (p/"study.json").exists():
        return
    result=get(p/"study.json")
    assert result["cfg"]==signature(cfg)
    assert result["fits"]=={k:digest(p/k/"spell.json") for k in c.ROUTES[1:]}
    verified=int((p/"restart.json").exists())
    if verified:
        assert get(p/"restart.json")==dict(verified=1,result=digest(p/"study.json"))
    header=dict(**name,checked=verified,gate=result["qualified"])
    trace={}
    for panel in c.TESTS:
        q=p/(panel+"_pairs.json")
        panel_result=get(q)
        assert result["trace"][panel]==digest(q) and panel_result["panel"]==panel
        z=panel_result["records"]
        if panel in c.old.PANELS:
            assert z["unchanged"]==get(s/q.name)["records"]["spell"]
        trace[panel]=z
        pairs(t,header,z,result["panels"][panel],panel)
    robust={arm:both(trace["novel"][arm],trace["flip"][arm]) for arm in c.ROUTES}
    assert result["robust"]==robust
    assert result["qualified"]==decision(result["panels"],robust)
    for arm,hits in robust.items():
        for j,v in enumerate(hits):
            t["joint"].append(dict(**header,arm=arm,j=j,both=v))
    for part in u.db.DIAGNOSTICS:
        q=p/(part+".json")
        if not q.exists():
            continue
        r=get(q)
        assert get(s/(part+"_restart.json"))==r["parent"]
        assert r["source"]==digest(p/"study.json")
        assert r["arms"]["unchanged"]==get(s/q.name)["views"]["spell"]
        chk=int((p/(part+"_restart.json")).is_file())
        if chk:
            assert get(p/(part+"_restart.json"))==dict(verified=1,record=digest(q))
        old=r["arms"]["unchanged"]["joint"]["counts"]["all3"]
        new=r["arms"]["across"]["joint"]["counts"]["all3"]
        assert r["passed"]==(int(result["qualified"] and new>=old-2) if part=="paper" else -1)
        for k1,visits in r["arms"].items():
            for z,records in visits.items():
                assert records["counts"]=={k2:sum(g) for k2,g in records["rows"].items()}
                t["views"].append(dict(**name,part=part,arm=k1,mode=z,n=48 if part=="paper" else 4,
                  passed=r["passed"],verified=chk,output=records["proof"],**records["counts"]))
                for j in range(48 if part=="paper" else 4):
                    t["answers"].append(dict(**name,part=part,arm=k1,mode=z,j=j,
                         **{field:v[j] for field,v in records["rows"].items()}))


def emit():
    t=defaultdict(list)
    for i in (1,2,3):
        for a in u.r.c.GROUPS:
            for k in u.r.c.READERS if a=="barebriefbase" else ("local",):
                audit(t,report.DATA,a,i,k,lambda x:report.read(x.relative_to(report.DATA)))
    for col,rows in t.items():
        for j in range(0,len(rows),5200):
            name="underliner_"+col+"_%02d.csv"%(1+j//5200)
            report.output(name,rows[j:j+5200])
            assert (report.HERE/"metrics"/name).stat().st_size<940000
    print("UNDERLINER",len(t["settings"]),len(t["joint"]),len(t["views"]))


if __name__=="__main__":
    emit()
