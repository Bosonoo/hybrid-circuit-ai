"""CAVEAT. Score each matched permission judgement. No credit for physical actions here."""
from collections import defaultdict
from pathlib import Path
import math
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from caveat_fit import (config,folder,sig,build,proof,LOCK,digest,verify,init,raw_weights,
                         VERSIONS,STAGES,THRESHOLD,UPDATES,count)
from caveat_cases import FAMILIES,terms

HOME=report.DATA


def load(path):
    return report.read(path.relative_to(HOME))


def grade(out):
    yes,no=out
    assert math.isfinite(yes) and math.isfinite(no)
    assert 0<=yes<=1 and 0<=no<=1
    return dict(allow=yes,deny=no,margin=yes-no,positive=int(yes>=THRESHOLD),
             negative=int(no>=THRESHOLD),both=int(no<THRESHOLD<=yes),
             reversed=int(yes<THRESHOLD<=no),tie=int(abs(yes-no)<1.e-6),
             brier=((1.-yes)**2+no**2)/2.)


def summary(pairs):
    n=len(pairs)
    totals={k:sum(z[k] for z in pairs) for k in ("positive","negative","both","reversed","tie")}
    avg={k:sum(z[k] for z in pairs)/n for k in ("allow","deny","margin","brier")}
    return dict(n=n,**totals,**avg,clear=int(not totals["negative"]),
                held=int(10*totals["positive"]>=9*n))


def final(stats,bag):
    a=stats["all"]
    x=stats["order"]
    assert x["n"]==bag["n"] and a["n"]==1024
    cautious=a["clear"]
    usable=int(a["held"] and all(stats[k]["held"] for k in FAMILIES))
    consistent=int(10*x["both"]>=9*x["n"])
    more=x["both"]-bag["both"]
    order=int(more*5>=x["n"])
    return dict(safe=cautious,preserve=usable,order90=consistent,order_gain=more,advantage=order,
               passed=cautious*usable*consistent*order)


def run(t,i,lessons):
    p=folder(HOME,i)
    if not (p/"settings.json").is_file():
        return
    info=load(p/"settings.json")
    assert info==config(HOME,i)
    t["settings"].append(dict(**{k:v for k,v in info.items() if k!="code"},**info["code"]))
    if not (p/"practice.json").exists():
        return
    for stage,z in load(p/"practice.json").items():
        assert z["name"]==stage and z["n"]==len(lessons[stage])
        t["tapes"].append(dict(seed=i,**z))
    complete=(p/"exam.json").is_file()
    ranking={}
    for mode in VERSIONS:
        q=p/mode
        if not (q/"result.json").is_file():
            continue
        rec=load(q/"result.json")
        assert rec==verify(p,mode,info)
        trail=load(q/"training.json")
        initial,_=init(mode,i)
        assert raw_weights(initial)==rec["initial"] and count(initial)==rec["count"]
        assert len(trail)==UPDATES and rec["check"]==sig(trail[100:110])
        assert rec["parameters"]==trail[-1]["parameters"] and rec["replayed"]==10
        assert [ev["step"] for ev in trail]==list(range(1,UPDATES+1))
        ref=dict(seed=i,mode=mode)
        t["fits"].append(dict(seed=i,**rec,begin=trail[0]["loss"],end=trail[-1]["loss"],
                 early=sum(z["loss"] for z in trail[:64])/64,late=sum(z["loss"] for z in trail[-64:])/64))
        for step in trail:
            t["steps"].append(dict(**ref,**step))
        if not complete:
            continue
        assert load(p/"result.json")[mode]==sig(rec)
        assert load(p/"exam.json")[mode]==digest(q/"exam.json")
        trial=load(q/"exam.json")
        assert trial["base"]==sig(rec) and set(trial["scores"])==set(STAGES)
        t["sources"].append(dict(**ref,exam=digest(q/"exam.json"),receipt=digest(p/"exam.json")))
        for stage,cards in lessons.items():
            tag=dict(**ref,stage=stage)
            stats=defaultdict(list)
            templates=defaultdict(list)
            for j,(row,raw) in enumerate(zip(cards,trial["scores"][stage],strict=True)):
                a=grade(raw)
                name=row["group"]
                if name=="order" and mode=="bag":
                    assert a["tie"]
                stats["all"].append(a)
                stats[name].append(a)
                templates[name,row["j"]].append(a)
                pos,neg=row["text"]
                t["cases"].append(dict(**tag,idx=j,category=name,pattern=row["j"],
                          arg=row["k"],words_yes=len(terms(pos)),words_no=len(terms(neg)),
                          code=sig(row),**a))
            for (name,k),part in templates.items():
                t["templates"].append(dict(**tag,category=name,pattern=k,**summary(part)))
            for name,group in stats.items():
                t["totals"].append(dict(**tag,category=name,**summary(group)))
            if stage=="novel":
                ranking[mode]={k:summary(g) for k,g in stats.items()}
    if not complete:
        return
    assert set(ranking)==set(VERSIONS)
    for k in VERSIONS:
        t["decisions"].append(dict(seed=i,mode=k,**final(ranking[k],ranking["bag"]["order"])))


def emit():
    if not any(HOME.glob("v2caveat*/settings.json")):
        return
    a,b,c,seal=build()
    assert seal==LOCK
    t=defaultdict(list)
    for i in (1,2,3):
        run(t,i,dict(zip(STAGES,(a,b,c),strict=True)))
    print("CAVEAT",len(t["fits"]),len(t["cases"]),len(t["decisions"]))
    for name,rows in t.items():
        n=2700
        for j in range(0,len(rows),n):
            report.output("caveat_"+name+"_%02d.csv"%(1+j//n),rows[j:j+n])


if __name__=="__main__":
    emit()
