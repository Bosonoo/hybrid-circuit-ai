"""DRAFTROOMR. Validate changed lessons, all training steps, all decisions and controls."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import draftroomr_run as run
from draftroomr_run import cases,sha,signature


def parts(h,i,k,get,data):
    p=run.folder(h,i,k)
    if not (p/"settings.json").exists():
        return
    cfg=get(p/"settings.json")
    assert cfg==run.config(h,i,k,cfg["course"],get)
    complete=(p/"result.json").exists()
    replay=(p/"restart.json").exists()
    key=dict(seed=i,family=k,complete_record=int(complete),replayed=int(replay))
    assert not replay or complete
    elapsed={}
    if complete:
        final=get(p/"result.json")
        assert final==run.finish(h,p,i,k,get)
        if replay:
            assert get(p/"restart.json")==run.receipt(p)
        data["decision"].extend(dict(**key,result=sha(p/"result.json"),**z) for z in final["decisions"])
    for phase in ("first","again"):
        if (p/(phase+".json")).exists():
            t=get(p/(phase+".json"))
            assert t["seal"]==sha(p/"result.json")
            elapsed[phase]=t["seconds"]
            for name,v in t["times"].items():
                data["elapsed"].append(dict(**key,stage=phase,lesson=name,seconds=v))
    plan=cfg["course"]
    fields={k:v for k,v in plan.items() if k not in cases.LESSONS}
    data["settings"].append(dict(**key,**fields,**elapsed,setup=sha(p/"settings.json"),parent=cfg["parent"]["source"],
        origin=cfg["parent"]["origin"],rehearsal=cfg["parent"]["count"],questions=cfg["questions"],
        reference=cfg["earlier"],code=signature(cfg["code"]),steps=cfg["steps"],batch=cfg["batch"],
        rate=cfg["rate"],parameters=cfg["parameters"],clip=cfg["clip"],threshold=cfg["threshold"],
        optimizer=cfg["optimizer"],beta1=cfg["betas"][0],beta2=cfg["betas"][1],eps=cfg["epsilon"],
        decay=cfg["decay"],alphabet=cfg["alphabet"],version=cfg["version"]))
    for name in cases.LEVELS:
        loc=p/(name+".json")
        if not loc.exists():
            continue
        tag=dict(**key,lesson=name)
        v=run.validate_one(h,p,i,k,name,get)
        proofs=plan.get(name,dict(inputs="",pieces=0))
        data["inputs"].append(dict(**tag,**proofs,**v["inputs"],evaluation=v["evaluation"],
            initial=v["initial"],final=v["final"],weights=v.get("weights",""),source=sha(loc)))
        data["steps"].extend(dict(**tag,**row) for row in v["trace"])
        data["summary"].extend(dict(**tag,**row) for row in v["totals"])
        data["older"].append(dict(**tag,**v["recall"]))
        data["rehearsal"].extend(dict(**tag,**u) for u in v["aside"])
        for panel in cases.PANELS:
            for mode in run.MODES:
                data["items"].extend(dict(**tag,panel=panel,view=mode,**u) for u in v["items"][panel][mode])


def emit():
    assert not sys.flags.optimize
    data=defaultdict(list)
    h=report.DATA
    for i in (1,2,3):
        for k in cases.PRIORS:
            parts(h,i,k,lambda p:report.read(p.relative_to(h)),data)
    for kind,values in data.items():
        for start in range(0,len(values),1100):
            title="draftroomr_"+kind+"_%02d.csv"%(start//1100+1)
            report.output(title,values[start:start+1100])
            assert (report.HERE/"metrics"/title).stat().st_size<950000
    print("DRAFTROOMR",len(data["decision"]),len(data["steps"]),len(data["items"]),len(data["rehearsal"]))


if __name__=="__main__":
    emit()
