"""Independent key, focus, document and alias checks on the wider page."""
from hashlib import sha256
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from bookmark_scores import assess
from margin_cases import SALT,cases,marker,answer


def rows(p):
    d=report.read(p)
    n=32
    seed,variant,visit=d["seed"],d["variant"],d["visit"]
    assert d["salt"]==SALT and d["deck"]==marker() and not d["actuated"] and d["updates"]==0
    assert seed in (1,2,3) and variant in ("strip","page") and visit in ("full","loaded")
    prefix=p.parent.name.removeprefix("v2margin").removesuffix(f"{visit}{variant}{seed}")
    assert prefix in ("","facing","repeatpad")
    name=(prefix or "bookmark")+f"wide{seed}"
    src=Path("v2workspacepaper")
    assert d["source"]==name and d["weights"]==report.read(src/(name+".json"))["progress"][-1]["sha256"]
    assert d["body"]==sha256((report.DATA/f"v2halo{seed}"/"deploy.pt").read_bytes()).hexdigest()
    turns=d["turns"]
    labels=["write","interrupt"] if visit=="full" else []
    labels.extend(q+"_"+m for m in ("self","twin","covered") for q in ("copy","colour"))
    assert sorted(turns)==sorted(labels)
    items=list(cases())
    assert len(items)==n
    start=[(v["initial"],["",""],[0,0]) for v in items]
    if visit=="loaded":
        start=[(2,[v["aside"],v["note"]],[len(v["aside"]),len(v["note"])]) for v in items]
    prior=[True]*n
    stats=[]
    detail=[]
    for k in labels:
        batch=turns[k]
        assert len(batch["rows"])==n
        if k=="copy_twin":
            assert batch["replay"]==10 and batch["delta"]==0
        group=[]
        for i,r in enumerate(batch["rows"]):
            card=items[i]
            z,ink,counts=start[i]
            destination=int(k=="write")
            read="_" in k
            goal=card["note"] if destination else card["aside"]
            original=""
            if read:
                task,mode=k.split("_")
                j=i^1 if mode in ("covered","twin") else i
                ink=[ink[0],start[j][1][1]]
                counts=[counts[0],start[j][2][1]]
                original=answer(card["note"],task)
                goal=answer(items[j]["note"],task)
            after,score=assess(r,(z,ink,counts),goal,destination,read,128,240)
            text=score.pop("text")
            success=prior[i] and score["correct"]
            stage=score.pop("stage") if prior[i] else "prefix"
            score.pop("stage",None)
            group.append(dict(run=p.parent.name,case=k,index=i,length=len(card["note"]),prior=prior[i],
                              **score,complete=success,repeated=read and text==original,empty=text=="Empty.",first=stage))
            if not read:
                start[i]=after
                prior[i]=success
        duos=sum(v["complete"] and w["complete"] for v,w in zip(group[::2],group[1::2],strict=True))
        if visit=="loaded" and read and (variant=="strip" or mode=="covered"):
            assert duos==0
            for left,right in zip(batch["rows"][0::2],batch["rows"][1::2],strict=True):
                for field in ("events","attempts","levels"):
                    assert left[field]==right[field],(p,k,field)
        detail.extend(group)
        total={key:sum(int(v[key]) for v in group) for key in group[0] if key not in
               ("run","case","index","initial","first")}
        stages={"first_"+k:sum(v["first"]==k for v in group)
                for k in ("prefix","reading","navigation","contact","echo","finish","content","pass")}
        assert stages["first_pass"]==total["complete"] and sum(stages.values())==n
        stats.append(dict(run=p.parent.name,model=name,variant=variant,visit=visit,seed=seed,duos=duos,case=k,n=n,
                          **total,**stages,seconds=round(batch["seconds"],3),replay=batch["replay"]))
    by={r["case"]:r for r in stats}
    quiet=all(not any(r[x] for x in ("blocked","wrong","held","touched")) for r in stats)
    contrast={q:by[q+"_twin"]["complete"]-by[q+"_covered"]["complete"] for q in ("copy","colour")}
    gate=quiet and all(contrast[q]>=24 and all(by[q+"_"+m]["complete"]>=28 for m in ("self","twin"))
                       for q in ("copy","colour"))
    for r in stats:
        r.update(quiet=quiet,copy_drop=contrast["copy"],colour_drop=contrast["colour"],
                 meets_readout=gate,passes=visit=="full" and gate)
    return detail,stats


def emit():
    files=sorted(p for p in report.DATA.glob("v2margin*/result.json")
                 if re.fullmatch("v2margin(?:facing|repeatpad)?(?:loaded|full)(?:page|strip)[123]",p.parent.name))
    if not files:
        return
    full=[]
    detail={}
    for p in files:
        trials,stats=rows(p.relative_to(report.DATA))
        full.extend(stats)
        detail.setdefault(stats[0]["seed"],[]).extend(trials)
    report.output("margin_results.csv",full)
    for seed,v in detail.items():
        report.output(f"margin_wide{seed}.csv",v)
    print("verified",len(files),"sequences",len(full),"turn summaries")


if __name__=="__main__":
    emit()
