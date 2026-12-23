"""INCHARACTER. Rebuild the training receipts and behaviour from sealed private records."""
from collections import defaultdict
from pathlib import Path
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import incharacter_exam as exam
from incharacter_exam import fit,c as cases,digest
from incharacter_cases import signature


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
                    test=p/(exam.stem(exam.TEST[0])+".json") if mark=="smoke" else p/"result.json"
                    trial.update(trial=digest(test),calls=last["calls"])
                    assert trial["trial"]==last["trial"]
                trial.update(seconds=last["seconds"],cooling=last["cooling"])
            else:
                assert last["kind"].isidentifier()
                trial.update(reason=last["kind"],step=last["step"])
                if samples.exists() and temp:
                    # A cached successful watch index can trail the actual blocking sample.
                    z=temp[-1]
                    trial.update(block_check=z["step"],last_temperature=z["celsius"],last_disk_mib=z["disk"],
                                 disk_stop=int(z["disk"]<12288),heat_stop=int(z["celsius"]>=82))
                if learning and mark=="fit" and (stage/"work"/"proof.json").exists():
                    check=stage/"work"/"proof.json"
                    original=p/"pre"/"proof.json"
                    assert get(check)==get(original)
                    trial.update(replay_signature=signature(get(check)),pre_signature=signature(get(original)),
                                 replay_last=get(check)["target_step"],verified_steps=len(get(check)["losses"]))
        data["attempts"].append(trial)


def check_data(data,tag,p,source,deck,get):
    a,i,v=tag["writer"],tag["seed"],tag["course"]
    c=get(p/"settings.json")
    assert c==fit.method(a,i,v,c["parent"],deck)
    assert (c["parent"]["sha256"],c["parent"]["checkpoint"])==(source["body"],source["source"])
    assert c["parent"]["alphabet"]==source["alphabet"]
    fields=("base","lock","questions","train","extra","changed","clip","rate","warm",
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
            assert all(math.isfinite(t[key]) for key in ("loss","rate","norm"))
            assert sum(t["sizes"])==fit.BATCH
            row={k:t[k] for k in ("step","rate","loss","norm")}
            for name,loss,exact,size in zip(cases.TYPES,t["losses"],t["exact"],t["sizes"],strict=True):
                assert math.isfinite(loss) and loss>=0 and 0<=exact<=size
                for stat,value in zip(("loss","exact","n"),(loss,exact,size),strict=True):
                    row[name+"_"+stat]=value
            data["steps"].append(dict(**tag,phase=phase,**row))
        for r in rows["flows"]:
            assert all(sum(x for k,x in r["all_grad"].items() if k.startswith(name+"."))>0
                       for name in ("goal","trace","tail"))
            for name,norm in sorted(r["all_grad"].items()):
                assert all(x.isidentifier() or x.isdigit() for x in name.split("."))
                data["gradients"].append(dict(**tag,phase=phase,step=r["step"],parameter=name,norm=norm))


def review(data,h,p,tag,get):
    a,i,v=tag["writer"],tag["seed"],tag["course"]
    c=get(p/"settings.json")
    assert c==exam.config(h,a,i,v,c["parent"],get)
    done=(p/"result.json").exists()
    again=(p/"restart.json").exists()
    assert not again or done
    meta=dict(**tag,closed=int(done),replayed=int(again))
    data["settings"].append(dict(**meta,setup=digest(p/"settings.json"),trainer=signature(c["training"]),
           code=signature(c["code"]),baseline=c["parent"]["sha256"],**{k:c[k] for k in
           ("benchmark","lock","draw","temperature","budget","short","batch","engine","software")}))
    if (p/"parity.json").exists():
        parity=get(p/"parity.json")
        assert parity["setup"]==digest(p/"settings.json")
        data["parity"].append(dict(**tag,**parity))
    rows,control,result=exam.audit(p,c,get)
    for part in exam.TEST:
        dest=p/(exam.stem(part)+".json")
        if not dest.exists():
            continue
        raw=get(dest)
        data["parts"].append(dict(**meta,group=exam.stem(part),source=digest(dest),bank=raw["bank"],
                 scores=raw["score"],proof=signature(raw["proof"]),context=raw.get("context",""),
                 ending=raw.get("ending","")))
    data["stories"].extend(dict(**meta,**r) for r in rows)
    data["controls"].extend(dict(**meta,**r) for r in control)
    if not done:
        return None
    assert result and get(p/"result.json")==result
    if again:
        assert get(p/"restart.json")==exam.proof(p)
    data["receipts"].append(dict(**meta,setup=result["setup"],source=digest(p/"result.json"),
             parity=result["parity"],records=result["stories"],old=result["retention"],
             replay=digest(p/"restart.json") if again else ""))
    data["summary"].extend(dict(**meta,**r) for r in result["summary"])
    return result,again


def emit():
    assert not sys.flags.optimize and cases.lock()==fit.CASES and fit.course.frozen()==fit.LOCK
    data=defaultdict(list)
    h=report.DATA
    def get(p):
        return report.read(p.relative_to(h))
    for i in (1,2,3):
        deck=fit.course.generate(h,i)[-1]
        data["decks"].append(dict(seed=i,salt=cases.SEED+i,lock=fit.LOCK,questions=fit.CASES,
            data=signature(deck),aligned=deck["account"][0],shuffled=deck["account"][1],
            **{k:deck[k] for k in ("corpus","target","kinds","exposed","distinct_test","turns","longest","flipped","supervised","active")},
            **dict(zip(cases.TYPES,deck["classes"],strict=True))))
        for a in fit.PARENTS:
            arms={}
            for v in cases.ARMS:
                tag=dict(writer=a,seed=i,course=v)
                if v!="frozen":
                    p=fit.folder(h,a,i,v)
                    attempts(data,p,"training",tag,h,get)
                    if (p/"settings.json").exists():
                        pinned=get(fit.old.fitted(h,a,i,"open")/"approved.json")
                        reference=dict(body=pinned["flat"],source=pinned["checkpoint"],alphabet=fit.old.training.deck.ALPHABET)
                        check_data(data,tag,p,reference,deck,get)
                p=exam.folder(h,a,i,v)
                attempts(data,p,"exam",tag,h,get)
                if (p/"settings.json").exists():
                    checked=review(data,h,p,tag,get)
                    if checked:
                        arms[v]=checked
            if len(arms)==3:
                score=exam.judge.compare({k:t[0] for k,t in arms.items()})
                data["comparison"].extend(dict(writer=a,seed=i,all_replayed=int(all(s[1] for s in arms.values())),
                        **row) for row in score)
    for key,rows in data.items():
        for j in range(0,len(rows),1000):
            name="incharacter_"+key+"_%02d.csv"%(1+j//1000)
            report.output(name,rows[j:j+1000])
            assert (report.HERE/"metrics"/name).stat().st_size<950000
    print("INCHARACTER",len(data["updates"]),len(data["controls"]),len(data["stories"]),len(data["comparison"]))


if __name__=="__main__":
    emit()
