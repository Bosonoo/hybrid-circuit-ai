"""CROSSORDER. Rebuild the training receipts and behaviour from sealed private records."""
from collections import defaultdict
from pathlib import Path
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import crossorder_exam as exam
from crossorder_exam import fit,cases,signature,digest


def attempts(data,p,section,tag,h,get):
    learning=section=="training"
    for dest in sorted(p.glob("*/begin.json")):
        stage=dest.parent
        z=get(dest)
        mark,n=z["phase"],z["attempt"]
        assert n>0 and stage.name==mark+str(n)
        assert mark in (fit.PHASES if learning else exam.PHASES)
        header=dict(phase=mark,attempt=n,actor=tag["writer"],seed=tag["seed"],course=tag["course"],held=fit.CASES)
        if learning:
            header.update(code=digest(Path(fit.__file__)),plan=fit.LOCK)
        else:
            header.update(source=digest(Path(exam.__file__)))
        assert z==header
        trial=dict(**tag,section=section,phase=mark,attempt=n,begin=digest(dest),status="pending")
        done=[stage/(kind+".json") for kind in ("finished","stop") if (stage/(kind+".json")).exists()]
        if done:
            end,=done
            last=get(end)
            assert last.get("begin",trial["begin"])==trial["begin"]
            trial.update(status=end.stem,end=digest(end))
            samples=stage/"samples.jsonl"
            if samples.exists():
                temp=report.read(samples.relative_to(h),lines=True)
                trial.update(checks=len(temp),samples=digest(samples))
                if temp:
                    trial.update(peak_temperature=max(t["celsius"] for t in temp),
                                 disk_low_mib=min(t["disk"] for t in temp),elapsed=temp[-1]["since"])
            if end.stem=="finished":
                assert digest(samples)==last["samples"]
                if learning:
                    trial["trial"]=digest(p/mark/"result.json")
                    assert trial["trial"]==last["source"]
                else:
                    test=exam.panel_key(p,cases.PANELS[0]) if mark=="smoke" else p/"result.json"
                    trial.update(trial=digest(test),calls=last["calls"])
                    assert trial["trial"]==last["trial"]
                trial.update(seconds=last["seconds"],cooling=last["cooling"])
            else:
                assert last["kind"].isidentifier()
                trial.update(reason=last["kind"],step=last["step"])
        data["attempts"].append(trial)


def check_data(data,tag,p,source,deck,get):
    a,i,v=tag["writer"],tag["seed"],tag["course"]
    c=get(p/"settings.json")
    assert c==fit.method(a,i,v,c["parent"],deck)
    assert (c["parent"]["sha256"],c["parent"]["checkpoint"])==(source["body"],source["source"])
    assert c["parent"]["alphabet"]==source["alphabet"]
    fields=("base","lock","questions","train","state","extra","changed","clip","rate","warm",
            "decay","schedule","dtype","optimizer","steps","reset","start","verify","ticks","batch","salt")
    data["training"].append(dict(**tag,settings=digest(p/"settings.json"),params=c["parent"]["count"],
        weights=source["body"],checkpoint=source["source"],alphabet=source["alphabet"],
        plan=signature(c["code"]),inputs=deck["account"][fit.COURSES.index(v)],data=signature(deck),
        beta1=c["betas"][0],beta2=c["betas"][1],**{k:c[k] for k in fields}))
    seal=digest(p/"settings.json")
    prior=None
    for phase in fit.PHASES:
        q=p/phase
        if not (q/"result.json").exists():
            return
        result=fit.reading(q,get)
        assert result["phase"]==phase and result["settings"]==seal
        rows=get(q/"steps.json")
        check=get(q/"proof.json")
        first,until,save=(1,fit.END,fit.START) if phase=="pre" else (fit.START+1,fit.STEPS,fit.STEPS)
        assert (result["first"],result["last"],result["saved"])==(first,until,save)
        assert len(rows["rows"])==result["updates"]==until+1-first
        assert result["initial"]!=result["trained"]
        assert check["target_step"]==fit.END and check["n"]==(fit.END-fit.START)*fit.TICKS*fit.BATCH
        assert [t["loss"] for t in rows["rows"] if fit.START<t["step"]<=fit.END]==check["losses"]
        if prior is not None:
            doc,earlier,proof=prior
            assert doc["frozen"]==result["frozen"] and doc["initial"]==result["initial"]
            assert doc["trained"]!=result["trained"]
            assert check==proof and earlier[-(fit.END-fit.START):]==rows["rows"][:fit.END-fit.START]
        prior=result,rows["rows"],check
        data["updates"].append(dict(**tag,receipt=digest(q/"result.json"),**result,
                    actions=check["decisions"],restart=check["model_optimizer_state"],n=check["n"]))
        for j,t in enumerate(rows["rows"],first):
            assert t["step"]==j and t["rate"]==fit.arc(j,fit.STEPS,fit.RATE,fit.WARM)
            assert all(math.isfinite(v) for v in t.values())
            assert t["story_exact"]<=8 and t["job_exact"]<=4 and t["item_exact"]<=4
            data["steps"].append(dict(**tag,phase=phase,**t))
        for r in rows["flows"]:
            assert min(r["all_grad"][k] for k in ("send.weight","contacts.weight"))>0
            for name,norm in sorted(r["all_grad"].items()):
                assert all(x.isidentifier() or x.isdigit() for x in name.split("."))
                data["gradients"].append(dict(**tag,phase=phase,step=r["step"],parameter=name,norm=norm))


def review(data,h,p,tag,get):
    a,i,v=tag["writer"],tag["seed"],tag["course"]
    c=get(p/"settings.json")
    assert c==exam.setup(h,a,i,v,get)
    again=(p/"restart.json").exists()
    done=(p/"result.json").exists()
    assert not again or done
    meta=dict(**tag,closed=int(done),replayed=int(again))
    data["settings"].append(dict(**meta,setup=digest(p/"settings.json"),trainer=signature(c["trainer"]),
         code=signature(c["code"]),**{k:c[k] for k in ("parent","origin","question","permission",
         "temperature","reference","step","short","initial","full","engine","samples")}))
    rows,paired,marks,doc=exam.audit(h,c,p,get)
    data["responses"].extend(dict(**meta,**r) for r in rows)
    for panel in cases.PANELS:
        file=exam.panel_key(p,panel)
        series=[z for z in rows if (z["form"],z["request"],z["order"])==panel]
        if not series:
            continue
        item=get(file)
        assert len(series)==2*cases.N and signature(series)==item["marks"]
        data["panels"].append(dict(**meta,panel=cases.title(panel),receipt=digest(file),
            first=item["last"][0],second=item["last"][1],**{k:item[k] for k in
            ("account","request","initial","data","marks")}))
    if not done:
        return
    assert doc and doc==get(p/"result.json")
    if again:
        assert exam.proof(p)==get(p/"restart.json")
    data["pairs"].extend(dict(**meta,**r) for r in paired)
    data["totals"].extend(dict(**meta,**r) for r in doc["totals"])
    data["stories"].extend(dict(**meta,**r) for r in marks)
    data["retention"].append(dict(**meta,result=digest(p/"result.json"),source=doc["sources"],
          short_data=doc["records"],paired=doc["coupled"],prior=digest(p/"single.json"),
          replay=digest(p/"restart.json") if again else "",**doc["retention"]))
    return doc,again


def emit():
    assert not sys.flags.optimize and cases.lock()==fit.CASES and fit.course.frozen()==fit.LOCK
    data=defaultdict(list)
    h=report.DATA
    def get(p):
        return report.read(p.relative_to(h))
    for i in (1,2,3):
        deck=fit.course.generate(h,i)[-1]
        data["decks"].append(dict(seed=i,salt=cases.SEED+i,lock=fit.LOCK,questions=fit.CASES,
            data=signature(deck),front=deck["account"][0],either=deck["account"][1],
            **{k:deck[k] for k in ("trials","terms","target","reversed","held_overlap","active","answer_ticks","maximum")},
            **dict(zip(cases.REQUESTS,deck["tasks"],strict=True))))
        for a in fit.PARENTS:
            arms={}
            for v in cases.LEVELS:
                tag=dict(writer=a,seed=i,course=v)
                if v!="frozen":
                    p=fit.folder(h,a,i,v)
                    attempts(data,p,"training",tag,h,get)
                    if (p/"settings.json").exists():
                        reference=get(exam.twin.baseline(h,a,i)/"settings.json")
                        check_data(data,tag,p,reference,deck,get)
                p=exam.folder(h,a,i,v)
                attempts(data,p,"exam",tag,h,get)
                if (p/"settings.json").exists():
                    checked=review(data,h,p,tag,get)
                    if checked:
                        arms[v]=checked
            if len(arms)==3:
                score=cases.compare({k:t[0] for k,t in arms.items()})
                data["comparison"].extend(dict(writer=a,seed=i,all_replayed=int(all(s[1] for s in arms.values())),
                        **row) for row in score)
    for key,rows in data.items():
        for j in range(0,len(rows),1000):
            name="crossorder_"+key+"_%02d.csv"%(1+j//1000)
            report.output(name,rows[j:j+1000])
            assert (report.HERE/"metrics"/name).stat().st_size<950000
    print("CROSSORDER",len(data["updates"]),len(data["responses"]),len(data["stories"]),len(data["comparison"]))


if __name__=="__main__":
    emit()
