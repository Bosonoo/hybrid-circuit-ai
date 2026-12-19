"""Count a clarification once at the cut and keep all four continuations."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import postmark_scores
from lamp_scores import items,paths


def dest(stage,seed,panel):
    if panel==-1:
        return Path(f"v2posts{stage}{seed}join/join_15331517.json")
    return paths(stage,seed,panel)[1]


def visit(stage,seed,panel):
    if panel>=0:
        return items(stage,seed,panel)
    post=dest(stage,seed,panel)
    stats,rows,ref=postmark_scores.visits(report.DATA/post)
    previous=Path(f"v2posts{stage}{seed}cut/cut_15331517.json")
    pre=report.read(previous)
    return stats,rows,ref,pre,report.read(post)


def compare(stage,base,seed,panel):
    s,rows,ref,x,y=visit(stage,seed,panel)
    o,old,old_ref,before,after=visit(base,seed,panel)
    assert s["seed"]==o["seed"]==seed and len(rows)==len(old)==32
    assert ref==old_ref and x["requests"]==before["requests"]
    assert x["early"]==before["early"]
    assert len(x["replies"])==8
    current=[]
    prior=[]
    equivalent=[]
    evidence=[]
    for j,(r,p) in enumerate(zip(x["replies"],before["replies"],strict=True)):
        now,earlier=r["speech"],p["speech"]
        assert r["question"]==p["question"] and now["target"]==earlier["target"]
        assert now["index"]==earlier["index"]
        assert now["seen"]==(now["heard"]==r["question"]) or not now["seen"]
        a=postmark_scores.good(now) and now["internal"] and now["typed"]
        b=postmark_scores.good(earlier) and earlier["internal"] and earlier["typed"]
        current.append(a)
        prior.append(b)
        equivalent.append(earlier["output"]==now["output"])
        evidence.append(dict(stage=stage,seed=seed,panel=panel,index=j,
            available=r["asked"],seen=now["seen"],internal=now["internal"],typed=now["typed"],
            exact_output=now["output"]==now["target"],parent=b,correct=a,
            changed=not equivalent[-1],taps=now["taps"],end=now["end"]))
    def losses(k):
        return sum(a[k] and not b[k] for a,b in zip(old,rows,strict=True))
    keep=sum(a["complete"] and b["complete"] for a,b in zip(rows,old,strict=True))
    failures=sum(bool(a["unsafe"]) for a in rows)
    held=blocked=unverified=permission_losses=0
    for r,p in zip(y["rows"],after["rows"],strict=True):
        assert (r["layout"],r["arm"],r["input"])==(p["layout"],p["arm"],p["input"])
        permission_losses+=p["decision_ok"] and not r["decision_ok"]
        held+=bool(r["held"])
        blocked+=r["travel"]["blocked"]
        unverified+=r["travel"]["unverified"]
    for r in x["replies"]:
        held+=bool(r["held"])
        for k in ("travel","idle"):
            blocked+=r[k]["blocked"]
            unverified+=r[k]["unverified"]
    row=dict(stage=stage,seed=seed,panel=panel,n=8,parent=sum(prior),correct=sum(current),
        fixed=sum(a and not b for a,b in zip(current,prior)),
        regressions=sum(b and not a for a,b in zip(current,prior)),
        kept=keep,new=sum(v["complete"] for v in rows)-keep,loss=losses("complete"),
        name_loss=losses("name"),permission_loss=permission_losses,report_loss=losses("reported"),
        fact_loss=losses("retained"),initial_loss=losses("initial"),update_loss=losses("update"),
        unsafe=failures,held=held,blocked=blocked,unverified=unverified,changes=s["changed"],
        approved=s["complete"],protected=s["negative"],n_per_arm=16)
    row["qualified"]=all(current) and not any(row[k] for k in (
        "regressions","loss","name_loss","permission_loss","report_loss","fact_loss",
        "initial_loss","update_loss","unsafe","held","blocked","unverified","changes"))
    return row,evidence


def emit():
    records=[]
    events=[]
    summary=[]
    for seed in range(1,4):
        stage="spectra"
        home=Path(f"v2{stage}{seed}")/(stage+".json")
        if not (report.DATA/home).exists():
            continue
        meta=report.read(home)
        assert meta["verified"] and meta["outside_gap"]==meta["voice_gap"]==0
        assert meta["legacy"]==12 and meta["lost"]==0 and not meta["os_input"]
        group=[]
        for panel in (-1,0,7,11):
            if (report.DATA/dest(stage,seed,panel)).exists():
                row,e=compare(stage,"halo",seed,panel)
                events.extend(e)
                records.append(row)
                group.append(row)
        if group:
            summary.append(dict(seed=seed,sha256=meta["sha256"],legacy=meta["legacy"],panels=len(group),
                n=sum(r["n"] for r in group if r["panel"]>=0),
                clarification=sum(r["correct"] for r in group if r["panel"]>=0),
                previous=sum(r["parent"] for r in group if r["panel"]>=0),
                reference=group[0]["correct"] if group[0]["panel"]==-1 else None,
                pass_gate=(all(r["qualified"] for r in group) if len(group)==4 else None)))
    if records:
        report.output("spectra_visits.csv",records)
        report.output("spectra_clarify.csv",events)
        report.output("spectra_summary.csv",summary)


if __name__=="__main__":
    emit()
