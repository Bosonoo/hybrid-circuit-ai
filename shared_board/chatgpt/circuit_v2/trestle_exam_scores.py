"""TRESTLE. Publish only numeric traces. Retain attempts and both sides of every comparison."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import trestle_play as page
import trestle_fit as fit
import violin_run as exam
import autograph_play as old
from autograph_scores import verify_words
from trestle_cases import lock,COURSES,PARENTS
from violin_cases import signature
from tokenizers import Tokenizer
H=report.DATA


def take(p,lines=False):
    return report.read(p.relative_to(H),lines=lines)


import trestle_route as run
import portage_play as ancestor
from mapfold import ROOTS,quartet
from portage_scores import verify_exam
from violin_cases import QUERIES,WORDINGS,TELLINGS
from trestle_route import digest


def prior_panels(h,a,i,k):
    p=ancestor.folder(h,a,i,k) if k=='paired' else old.folder(h,a,i,k)
    if not (p/"restart.json").is_file():
        return
    cfg=take(p/"settings.json")
    assert take(p/"result.json")==old.finalize(p,cfg)
    assert take(p/"restart.json")["result"]==exam.digest(p/"result.json")
    return {v:old.paper(p,v,cfg)[1]["data"] for v in old.PANELS+old.OLD}


def earlier(t,h,a,i,new,tag):
    worst=0.
    for k in ("paired","independent","fade"):
        old_tests=prior_panels(h,a,i,k)
        if not old_tests:
            return
        for panel,before in old_tests.items():
            after=new[panel]
            n=before["totals"]["n"]
            assert after["totals"]["n"]==n
            cols=["valid","immediate","later","keep","edit","item","job","success"] if panel in old.PANELS else [
                  name for name in before["totals"] if name!="n"]
            if panel in old.PANELS and panel!="assigned":
                cols.append("line")
            for col in cols:
                x=before["totals"][col]
                y=after["totals"][col]
                paired=list(zip(before["trials"],after["trials"],strict=True))
                assert n==len(paired) and all(l["j"]==r["j"] for l,r in paired)
                fixed=sum((1-l[col])*r[col] for l,r in paired)
                lost=sum(l[col]*(1-r[col]) for l,r in paired)
                assert x+fixed-lost==y
                decline=100*(x-y)/n
                t["retention"].append(dict(**tag,baseline=k,panel=panel,metric=col,n=n,before=x,
                                      after=y,repairs=fixed,lost=lost,pp=decline))
                worst=max(worst,decline)
    return worst


def observe(t,h,a,i,k,codec):
    p=page.folder(h,a,i,k)
    if not (p/"settings.json").is_file():
        return None
    tag=dict(actor=a,seed=i,course=k)
    cfg=take(p/"settings.json")
    assert cfg["arm"]==a and cfg["seed"]==i and cfg["version"]==k
    assert cfg["loaded"]==take(fit.folder(h,a,i,k)/"approved.json")["flat"]
    assert cfg["seal"]==old.lock() and cfg["snapshot"]==lock() and cfg["clock"]==exam.SEAL
    assert cfg["signature"]==fit.signature(fit.code())
    assert all(exam.digest(Path(__file__).with_name(n+".py"))==v for n,v in cfg["audit"].items())
    t["execution"].append(dict(**tag,settings=exam.digest(p/"settings.json"),loaded=cfg["loaded"],
              parent=cfg["parent"],seal=cfg["snapshot"],clock=cfg["clock"],letters=cfg["alphabet"],
              **{"code_"+x:y for x,y in cfg["audit"].items()}))
    scores=verify_exam(p,cfg,t,tag)
    papers={}
    for v in old.PANELS+old.OLD:
        if not (p/(v+".json")).exists():
            continue
        text,meta=old.paper(p,v,cfg)
        assert meta==take(p/(v+".json"))
        if v in old.PANELS:
            verify_words(codec,text,v)
        papers[v]=meta["data"]
        t["old"].append(dict(**tag,test=v,seconds=meta["seconds"],checksum=meta["proof"],**meta["data"]["totals"]))
        t["old_trials"].extend(dict(**tag,test=v,**z) for z in papers[v]["trials"])
    if not (p/"restart.json").exists():
        return scores
    assert take(p/"result.json")==old.finalize(p,cfg)
    assert take(p/"restart.json")["result"]==exam.digest(p/"result.json")
    worst=earlier(t,h,a,i,papers,tag)
    if worst is not None and scores:
        full=take(p/"world"/"result.json")["score"]["passed"]
        old_ok=all(papers[v]["totals"]["passed"] for v in ("word","begin","assigned"))
        t["gate"].append(dict(**tag,events=full,earlier=worst,known=int(old_ok),
                      qualified=int(full and worst<=2 and old_ok)))
    return scores



def previous(h,a,i):
    p=ancestor.folder(h,a,i,"paired")/"world"
    if not (p/"checked.json").exists():
        return
    values=exam.verify(p,exam.encoding(h),take(p/"result.json"))
    assert take(p/"checked.json")==exam.check(p,exam.read(p/"answers.private"))
    return values


def attempts(tag,p,t):
    for f in sorted(p.glob("*/started.json")):
        s=f.parent
        b=take(f)
        mode="again" if b["again"] else "first"
        e=b["engine"]
        assert s.name==mode+str(b["attempt"]) and b["code"]==digest(Path(run.__file__))
        assert (b["actor"],b["seed"],b["course"])==(tag["actor"],tag["seed"],tag["course"])
        label=dict(**tag,engine=e,phase=mode,attempt=b["attempt"],begin=digest(f))
        t["attempts"].append(label)
        if (s/"stopped.json").exists():
            t["stops"].append(dict(**label,**take(s/"stopped.json")))
            continue
        if not (s/"completed.json").exists():
            continue
        d=take(s/"completed.json")
        assert d["started"]==label["begin"] and d["setup"]==digest(p/"settings.json")
        assert d["proof"]==digest(p/("restart.json" if b["again"] else "results.json"))
        assert d["samples"]==("cpu" if e=="cpu" else digest(s/"samples.jsonl"))
        monitor=[] if e=="cpu" else take(s/"samples.jsonl",True)
        t["timing"].append(dict(**label,seconds=d["seconds"],ticks=d["ticks"],samples=d["samples"],
            hottest=max((r["celsius"] for r in monitor),default=0),count=len(monitor),
            remaining=min((r["disk"] for r in monitor),default=0),proof=digest(s/"completed.json")))


def routes(t,h,a,i,k):
    p=run.folder(h,a,i,k)
    tag=dict(actor=a,seed=i,course=k)
    attempts(tag,p,t)
    if not (p/"settings.json").exists():
        return
    cfg=take(p/"settings.json")
    parent=fit.parent.folder(h,a,i,"paired") if k=="prior" else fit.folder(h,a,i,k)
    auth=take(parent/"approved.json")
    assert cfg["model"]==auth["flat"] and cfg["checkpoint"]==auth["checkpoint"]
    assert (cfg["actor"],cfg["seed"],cfg["course"])==(a,i,k)
    assert cfg["lock"]==lock() and cfg["ids"]==run.IDS
    assert cfg["files"]=={s:digest(Path(__file__).with_name(s+".py")) for s in run.FILES}
    assert cfg["parity"]["exact"]==216 and cfg["parity"]["active"]>0
    meta=dict(**{z:v for z,v in cfg.items() if z not in ("files","parity","ids")},**cfg["parity"],
        **{"code_"+s:v for s,v in cfg["files"].items()},identities=signature(cfg["ids"]),source=digest(p/"settings.json"))
    t["route_settings"].append(meta)
    if not (p/"results.json").exists():
        return
    rec=take(p/"results.json")
    assert rec["settings"]==digest(p/"settings.json") and rec["responses"]==digest(p/"choices.private")
    tape=run.read(p/"choices.private")
    items,groups,scores=run.grades(tape)
    assert rec["items"]==signature(items) and rec["groups"]==signature(groups)
    assert len(items)==rec["replies"]==1152 and scores==rec["scores"]
    assert set(rec["checkpoints"])=={s+str(n) for s in TELLINGS for n in range(3)}
    for s,v in rec["checkpoints"].items():
        assert v==digest(p/(s+".state"))
    restarted=(p/"restart.json").exists()
    if restarted:
        assert take(p/"restart.json")==dict(result=digest(p/"results.json"),confirmed=1152,states=72)
    for key,values in (("route_items",items),("groups",groups),("panels",scores)):
        t[key].extend(dict(**tag,engine=cfg["engine"],restarted=int(restarted),**x) for x in values)
    common=[x for x in scores if x["edition"]==0 and x["wording"]<2]
    new=[x for x in scores if x not in common]
    assert len(common)==4 and len(new)==14
    # The new panels inherit the group criterion. The old panels require both conditions.
    t["routes"].append(dict(**tag,engine=cfg["engine"],restarted=int(restarted),source=digest(p/"results.json"),
        answers=rec["responses"],items=rec["items"],groups=rec["groups"],restored=signature(rec["checkpoints"]),
        both=sum(x["both"] for x in common),quartets=sum(x["complete"] for x in common),
        base_pass=sum(x["passed"] for x in common),new_pass=sum(int(x["complete"]>=6) for x in new),
        transfer=int(all(x["complete"]>=6 for x in new)),standard=int(all(x["passed"] for x in common))))
    return scores if restarted else None


def rows(values,s,w):
    out={(x["j"],x["question"]):x["correct"] for x in values["items"]
                 if x["telling"]==s and x["wording"]==w}
    assert len(out)==512 and all((j,q) in out for j in range(64) for q in QUERIES)
    return out


def compare(t,a,i,results,routes):
    for k,b in (("addition","prior"),("product","prior"),("product","addition")):
        if results[k] and results[b]:
            for s in TELLINGS:
                for w in WORDINGS:
                    left,right=[rows(results[key],s,w) for key in (b,k)]
                    def full(m):
                        return sum(all(m[j,"location"] for j in quartet(g)) for g in ROOTS)
                    for name in (*QUERIES,"all"):
                        keys=[x for x in left if x[1]==name or name=="all"]
                        old=sum(left[x] for x in keys)
                        new=sum(right[x] for x in keys)
                        fixes=sum(right[x]*(1-left[x]) for x in keys)
                        harms=sum(left[x]*(1-right[x]) for x in keys)
                        assert old+fixes-harms==new
                        t["changes"].append(dict(actor=a,seed=i,course=k,against=b,telling=s,wording=w,
                            metric=name,n=len(keys),before=old,after=new,repairs=fixes,lost=harms,pp=100*(new-old)/len(keys),
                            place_before=full(left),place_after=full(right)))
        if routes[k] and routes[b]:
            for x,y in zip(routes[b],routes[k],strict=True):
                ident={z:x[z] for z in ("edition","telling","wording")}
                assert all(y[z]==v for z,v in ident.items())
                t["gains"].append(dict(actor=a,seed=i,course=k,against=b,**ident,
                    both_before=x["both"],both_after=y["both"],before=x["complete"],after=y["complete"],
                    added=y["complete"]-x["complete"]))
    def here(x):
        return x["actor"]==a and x["seed"]==i
    for k in COURSES:
        ready=[x for x in t["gate"] if here(x) and x["course"]==k]
        changes=[x for x in t["changes"] if here(x) and x["course"]==k and x["against"]=="prior"]
        if not ready or not changes or not routes[k]:
            continue
        assert len(ready)==1 and len(changes)==36
        pairs=[x for x in t["routes"] if here(x) and x["course"]==k]
        assert len(pairs)==1
        old=ready[0]
        routed=pairs[0]
        worst=min(x["pp"] for x in changes)
        place=min(x["place_after"] for x in changes)
        ability=int(routed["transfer"] and routed["standard"] and old["qualified"] and place>=6 and worst>=-2.)
        t["overall"].append(dict(actor=a,seed=i,course=k,prior_legacy_drop=old["earlier"],
            old_component=worst,route=routed["standard"],transfer=routed["transfer"],
            minimum_place=place,earlier=old["known"],events=old["events"],qualified=ability))
        if k!="product" or not routes["addition"]:
            continue
        matched=[x["added"] for x in t["gains"] if here(x) and x["against"]=="addition"
                 and x["edition"]==0 and x["wording"]<2]
        if len(matched)==4:
            t["effect"].append(dict(actor=a,seed=i,average=sum(matched)/4,
                no_regression=int(worst>=-2. and old["earlier"]<=2.),qualified=ability,
                advantage=int(ability and sum(matched)>=8)))


def emit():
    t=defaultdict(list)
    codec=Tokenizer.from_file(str(H/"v2books/edition1/alphabet.json"))
    for i in (1,2,3):
        for a in PARENTS:
            parent=previous(H,a,i) if run.folder(H,a,i,"prior").exists() else None
            results={"prior":parent}
            for k in COURSES:
                results[k]=observe(t,H,a,i,k,codec)
            scored={k:routes(t,H,a,i,k) for k in run.ARMS}
            compare(t,a,i,results,scored)
    for name,records in t.items():
        size=185 if name in ("route_settings","execution") else 890
        for j in range(0,len(records),size):
            report.output("trestle_exam_"+name+"_%02d.csv"%(1+j//size),records[j:j+size])
    print("TRESTLE exam",len(t["routes"]),len(t["results"]),len(t["gains"]),len(t["overall"]))


if __name__=="__main__":
    emit()
