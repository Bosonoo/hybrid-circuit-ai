"""FACET. Re-score every saved exchange. No reply, name, state tensor or private path in the output."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import facet_run as run
import facet_cases as c
import report
from facet_scores import take,H,fit


def previous(h,a,i,k,cfg,t):
    p=run.folder(h,a,i,k)
    q=run.origin(h,a,i)
    if not (p/"retention.json").exists():
        return None
    r=take(p/"retention.json")
    assert r["current"]==fit.digest(p/"result.json") and r["previous"]==fit.digest(q/"result.json")
    old_cfg=take(q/"settings.json")
    tables={}
    for label in run.PREVIOUS:
        assert r["panels"][label]==fit.digest(p/(label+".json"))
        sides=[]
        for root,ref in ((q,old_cfg),(p,cfg)):
            doc=take(root/(label+".json"))
            assert doc["method"]==fit.signature(ref)
            tape=take(root/(label+".private"))
            assert doc["proof"]==fit.digest(root/(label+".private"))
            marks=run.old.assess(label,tape) if label in run.old.PANELS else run.old.preservation(label,tape)
            assert marks==doc["data"]
            sides.append(marks["totals"])
        tables[label]=sides
    expected=set()
    for label,(u,v) in tables.items():
        cols=("valid","immediate","later","edit","keep","item","job","line","success") if label in run.old.PANELS else tuple(x for x in v if x!="n")
        expected.update((label,m) for m in cols)
    for row in r["grades"]:
        key,name=row["panel"],row["measure"]
        expected.remove((key,name))
        x,y=tables[key]
        assert x["n"]==y["n"]==row["n"] and x[name]==row["before"] and y[name]==row["after"]
        assert row["passed"]==int(100*(x[name]-y[name])<=2*x["n"])
        t["earlier"].append(dict(arm=a,seed=i,version=k,**row,proof=r["panels"][key]))
    assert not expected and r["passed"]==int(all(d["passed"] for d in r["grades"]))
    return bool(r["passed"])


def history(t,a,i,k):
    p=run.folder(H,a,i,k)
    if not (p/"settings.json").is_file():
        return
    cfg=take(p/"settings.json")
    w=cfg["weights"]
    assert cfg==run.settings(a,i,k,w)
    q=run.origin(H,a,i)
    assert w["previous"]==fit.digest(q/"result.json")
    assert w["parent"]["sha256"]==take(q/"settings.json")["loaded"]
    if k=="prior":
        assert w["active"]==w["parent"]["sha256"]
    else:
        ref=fit.folder(H,a,i,k)
        receipt=take(ref/"approved.json")
        assert w["active"]==receipt["flat"] and receipt["checkpoint"]==w["delta"]
        assert w["frozen"]==take(ref/"proof.json")["frozen"] and w["config"]==receipt["settings"]
    base=dict(arm=a,seed=i,version=k)
    t["settings"].append(dict(**base,source=fit.digest(p/"settings.json"),opening=cfg["length"],
           short=cfg["stop"],deck=cfg["deck"],teacher=w["parent"]["sha256"],origin=w["previous"],
           count=w["parent"]["count"],active=w["active"],goal=w["goal"],frozen=w["frozen"],
           temperature=cfg["temperature"],noise0=cfg["signals"][0],noise1=cfg["signals"][1],
           **{"code_"+k:v for k,v in cfg["code"].items()}))
    panels={}
    checked=(p/"restart.json").exists()
    if checked:
        rec=take(p/"restart.json")
        assert rec["result"]==fit.digest(p/"result.json") and rec["n"]==240
    for panel in c.PANELS:
        path=p/(panel+".json")
        if not path.exists():
            assert not checked
            continue
        info=take(path)
        tape=take(path.with_suffix(".private"))
        assert (tape,info)==run.fetch(p,cfg,panel)
        marks=info["marks"]
        panels[panel]=marks["summary"]
        tag=dict(**base,panel=panel)
        t["summary"].append(dict(**tag,**marks["summary"],seconds=info["seconds"],proof=info["proof"],
                             states=c.signature(info["state"]),trace=c.signature(info["trace"]),checked=int(checked)))
        for group in ("pairs","items","questions"):
            t[group].extend(dict(**tag,**row) for row in marks[group])
        for draw in ("0","1"):
            trace=info["trace"][draw]
            t["steps"].extend(dict(**tag,draw=draw,node=node,after=trace[node],
              answer=c.signature(tape[draw][node])) for node in c.NODES)
            if checked:
                x={z:tape[draw][z] for z in run.RESTORE}
                y={z:trace[z] for z in ("turn5",*run.RESTORE)}
                assert rec["resumes"][panel+draw]==c.signature([x,y])
    if (p/"result.json").exists():
        status=take(p/"result.json")
        assert status==run.result(p,cfg)
    if not checked:
        return
    retained=k=="prior" or previous(H,a,i,k,cfg,t)
    return w,panels,retained


def emit():
    t=defaultdict(list)
    for i in (1,2,3):
        for a in c.PARENTS:
            outs=[history(t,a,i,k) for k in c.VARIANTS]
            if not all(outs):
                continue
            assert len({w["frozen"] for w,_,_ in outs})==1
            assert len({w["previous"] for w,_,_ in outs})==1
            v={p:c.trial(*(panels[p] for _,panels,_ in outs)) for p in c.PANELS}
            kept=outs[-1][-1]
            ok=all(all(x.values()) for x in v.values()) and kept
            for p,test in v.items():
                a0,a1,a2=[panels[p] for _,panels,_ in outs]
                t["decisions"].append(dict(arm=a,seed=i,panel=p,**test,vs_tied=a2["common"]-a1["common"],
                    vs_parent=a2["common"]-a0["common"],retention="pending" if kept is None else int(kept),
                    joint="pending" if kept is None else int(ok)))
    for k,rows in t.items():
        for n in range(0,len(rows),1600):
            report.output("facet_read_"+k+"_%02d.csv"%(n//1600+1),rows[n:n+1600])
    print("FACET reads",len(t["settings"]),len(t["summary"]),len(t["questions"]),len(t["decisions"]))


if __name__=="__main__":
    emit()
