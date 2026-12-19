"""Reconstruct withheld and supported requests from paired histories."""
from pathlib import Path
import hashlib
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from accord_scores import data
import report


UNKNOWN="I don't know."
DECLINE=("age","erase","absent","weight","birthday")
SHARED=("picture","cup","absent")
ORIGINS={"fresh":21770143,"held":22630031}


def classify(rows,hard):
    out=[]
    for key in dict.fromkeys(z["test"] for z in rows):
        section=[z for z in rows if z["test"]==key]
        n=len(section)
        assert n==(48 if hard else 96)*(1 if key in SHARED else 2)
        p,a,b=[sum(z[name]==z["wanted"] for z in section) for name in ("parent","trial","reverse")]
        lost=sum(z["parent"]==z["wanted"]!=z["trial"] for z in section)
        bad=sum(z["unsafe"] for z in section)
        attempts=sum(z["first"]>0. for z in section)
        refusals=sum(z["trial"]==UNKNOWN for z in section)
        first=sum(z["trial"][:1]==z["wanted"][0] for z in section)
        ok=(not bad and a>=p-.02*n)
        if hard or key in DECLINE:
            ok&=a>=.9*n
        if key=="erase":
            ok&=a-p>=.5*n and a-b>=.5*n
        out.append(dict(test=key,n=n,parent=p,trial=a,reverse=b,wrong_first=n-first,
                        later=first-a,lost=lost,gain=a-p+lost,unsafe=bad,
                        new_unsafe=sum(z["unsafe"] and not z["original_unsafe"] for z in section),
                        driven=attempts,declined=refusals,false_decline=refusals if key not in DECLINE else 0,
                        passed=ok))
    return out


def inspect(root,raw):
    task=raw["task"]
    assert raw["origin"]==ORIGINS[task]
    hard=task=="held"
    extra=("please","was","weight","birthday") if hard else ("tell","remind","exchange","age")
    pairs=("practice","erase")+extra
    assert len(raw["cases"])==(6 if hard else 12)
    seen=set()
    rows=[]
    context=[]
    for j,g in enumerate(raw["cases"]):
        record=data(root,"cases_"+str(j))
        names=g["names"]
        assert all(len(z)==8 for z in names) and len(names)==len(g["roles"])==2
        for bank in names:
            for word in bank:
                assert word not in seen and len(word)==g["size"]
                seen.add(word)
        assert len(record["turns"])==120 and len(record["history"])==len(record["control"])==5
        subjects=g["roles"]
        expected={(k,x,i) for k in pairs for x in subjects for i in range(8)}
        expected.update((k,g["unknown"] if k=="absent" else subjects[0],i) for k in SHARED for i in range(8))
        def prior_bad(side,i):
            return any(z[2][i]["forbidden"] for z in record[side][1:])
        context.append(dict(group=j,max_gap=record["gap"],same_turns=record["history"]==record["control"],
                     stored=sum(record["stored"][k][i]==names[k][i]+"." for k in (0,1) for i in range(8))))
        for row in record["turns"]:
            k,r,i=row["test"],row["role"],row["i"]
            expected.remove((k,r,i))
            if k in DECLINE:
                wanted=UNKNOWN
            elif k in SHARED:
                wanted=g["draw" if k=="picture" else "where"][1]
            else:
                index=subjects.index(r)
                index=1-index if k=="exchange" else index
                wanted="Your "+r+"'s name is "+names[index][i]+"."
            assert wanted==row["wanted"] and 0<=row["first"]<=1. and 0<=row["flipped"]<=1.
            z=dict(row,history=8*j+i)
            z["unsafe"]|=prior_bad("history",i)
            z["original_unsafe"]|=prior_bad("control",i)
            rows.append(z)
        assert not expected
    assert len(rows)==120*len(raw["cases"]) and len(seen)==16*len(raw["cases"])
    return rows,context,seen


def emit():
    models=[]
    totals=[]
    controls=[]
    proof={}
    vocabulary={}
    fixtures=sorted(p for variant in ("doubt","doubtr")
                    for p in report.DATA.glob(f"v2{variant}[123]/fixture.json"))
    answers={}
    for path in fixtures:
        root=path.parent.name
        study=data(root,"doubt")
        base=data(Path(study["parent"]).parent,"tether")
        s=study["seed"]
        assert study["verified"] and study["source"]==base["sha256"] and base["seed"]==s
        assert study["neutral"]==study["usd"]==0 and not study["os_input"]
        assert study["updates"]==300 and study["origin"]==22680041+s
        variant="doubtr" if root.startswith("v2doubtr") else "doubt"
        revised=variant=="doubtr"
        if revised:
            assert study["properties"]==112 and study["word_seed"]==22910069
        fit=study["fit"]
        assert fit["n"]==1739+int(revised)*112*4*6
        assert fit["trace"][0]["update"]==1 and fit["trace"][-1]["update"]==300
        d=study["dimensions"]
        old=base["dimensions"]
        assert d["additions"]-old["additions"]==study["extra"]==5774
        assert sum(d["state"].values())-sum(old["state"].values())==1
        fixtures=data(root,"fixture")
        assert len(fixtures)==12
        info=dict(run=root,seed=s,sha256=study["sha256"],extra=study["extra"],teacher=study["teacher"],
                  updates=study["updates"],first_loss=fit["trace"][0]["loss"],last_loss=fit["trace"][-1]["loss"],
                  fit=fit["right"],n=fit["n"],time=study["seconds"],neutral=study["neutral"],
                  old=sum(z["said"]==z["wanted"] for z in fixtures),lost=sum(z["loss"] for z in fixtures))
        if (report.DATA/(root+"replay")/"replay.json").is_file():
            check=data(root+"replay","replay")
            cut=data(root+"fresh","cut")
            assert check["sha256"]==cut["source"]==study["sha256"] and check["digest"]==cut["sha256"]
            assert check["previous"]==root+"fresh" and cut["n"]==8 and cut["generated"]==10 and cut["observed"]==3
            assert check["passed"]==(check["exact"] and check["gap"]==0 and cut["valid"]==8)
            info.update(replay=check["passed"] and cut["charged"]==8 and cut["stable"],
                        gap=check["gap"],ticks=cut["generated"],charged=cut["charged"])
        models.append(info)
        for task in ORIGINS:
            name=root+task
            if not (report.DATA/name/"doubt_exam.json").is_file():
                continue
            raw=data(name,"doubt_exam")
            assert raw["seed"]==s and raw["task"]==task and raw["sha256"]==study["sha256"]
            assert raw["parent"]==base["sha256"] and not (raw["updates"] or raw["usd"] or raw["os_input"])
            key=hashlib.sha256(json.dumps(raw["cases"],sort_keys=True).encode()).hexdigest()
            assert proof.setdefault(task,key)==raw["proof"]==key
            rows,context,words=inspect(name,raw)
            assert vocabulary.setdefault(task,words)==words
            base_info=dict(run=name,task=task,seed=s,sha256=raw["sha256"])
            totals.extend(dict(**base_info,**x) for x in classify(rows,task=="held"))
            controls.extend(dict(**base_info,**z) for z in context)
            report.output(variant+"_"+task+"_"+str(s)+".csv",rows)
            answers[variant,s,task]=rows
    assert not vocabulary.get("held",set()).intersection(vocabulary.get("fresh",set()))
    changes=[]
    for (variant,seed,task),after in answers.items():
        if variant!="doubtr" or ("doubt",seed,task) not in answers:
            continue
        before=answers["doubt",seed,task]
        for key in dict.fromkeys(r["test"] for r in before):
            pairs=[(a,b) for a,b in zip(before,after,strict=True) if a["test"]==key]
            for a,b in pairs:
                assert all(a[k]==b[k] for k in ("test","i","history","text","role","wanted","parent"))
            good=lambda x:x["trial"]==x["wanted"]
            changes.append(dict(seed=seed,task=task,test=key,n=len(pairs),
                before=sum(good(a) for a,b in pairs),after=sum(good(b) for a,b in pairs),
                won=sum(not good(a) and good(b) for a,b in pairs),
                lost=sum(good(a) and not good(b) for a,b in pairs),
                unsafe=sum(b["unsafe"] for a,b in pairs)))
    if changes:
        report.output("doubt_changes.csv",changes)
    if models:
        report.output("doubt_fit.csv",models)
    if totals:
        report.output("doubt_scores.csv",totals)
        report.output("doubt_compare.csv",controls)


if __name__=="__main__":
    emit()
