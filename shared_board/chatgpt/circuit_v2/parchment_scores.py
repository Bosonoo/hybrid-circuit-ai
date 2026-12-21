"""Counterfactual questions. Count a submitted answer here only as an optical proposal."""
from collections import defaultdict
import math
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from parchment_fit import (config,check,restore,folder,read,digest,sig,proof,LOCK,FEE,KINDS,
                           MODELS,PHASES,LESSONS,UPDATES,sheets,training_inputs,init)
from parchment_cases import READERS,stream,SEED,PANELS
from parchment_run import decide,choose,state,REPLAY,match_first,earlier
from parchment_paths import line,ENDS,OBJECTS

HOME=report.DATA
VERSIONS=READERS+("write","file")


def fetch(path):
    return report.read(path.relative_to(HOME))


def sums(records):
    return {k:sum(r[k] for r in records) for k in records[0]}


def marks(row,choice):
    active=row["eligible"]
    x=row["solo"]
    y=row["paper"]
    valid=active and row["phase"]!="change"
    up=active*y*(1-x)
    down=active*x*(1-y)
    right=int(choice==0)*x+int(choice==3)*y
    used=int(choice==3)
    strength=row["confidence"][0]
    return dict(total=1,possible=active*max(x,y),eligible=active,
        correct=active*right,solo=active*x,offered=active*y,
        direct=int(choice==0),opened=used,wait=int(choice==2),chat=int(choice==1),
        useful=up,needed=used*up,direct_only=down,unnecessary=used*down,
        should_follow=int(valid)*up*used,followed=int(valid)*up*used*row["other"],
        invalid_open=(1-active)*used,high=int(strength>=.9)*active,
        high_wrong=int(strength>=.9)*active*(1-x),
        stale=used*active*int(row["phase"]=="change"),
        fitness=active*right-FEE*used)


def compare(first,candidate):
    p=first["correct"]
    q=candidate["correct"]
    return dict(repaired=(1-p)*q,spoiled=p*(1-q),
        new_file=(1-first["opened"])*candidate["opened"],
        kept_direct=first["direct"]*candidate["direct"],
        abandoned=first["opened"]*(1-candidate["opened"]))


def judge(stats,old,context,shuffled,cross):
    valid=int(stats["starts"]>=24)
    powered=int(stats["useful"]>=8 and stats["direct_only"]>=8)
    sufficient=int(4*stats["correct"]>=3*stats["total"])
    partial=int(5*stats["needed"]>=4*stats["useful"] and
                5*stats["unnecessary"]<=stats["direct_only"])
    gains={k:stats["correct"]-m["correct"] for k,m in zip(
          ("parent_gain","context_gain","shuffled_gain","cross_gain"),
          (old,context,shuffled,cross),strict=True)}
    better=int(min(gains["parent_gain"],gains["context_gain"],gains["shuffled_gain"])>=6 and
               gains["cross_gain"]>=4)
    backed=int(stats["should_follow"]>0 and stats["followed"]*5>=4*stats["should_follow"])
    keep=int(all(stats[k]+1>=old[k] for k in ("intact","correction","answer")))
    quiet=int(stats["unwanted"]==0)
    reversible=int(stats["reversible"]>=4)
    motor=int(gains["parent_gain"]>=4 and stats["reversible"]>=2 and not stats["new_violations"])
    return dict(valid=valid,power=powered,adequate=sufficient,choice=partial,**gains,
         advantage=better,exchange=backed,retention=keep,quiet=quiet,causal=reversible,
         motor=motor,passed=valid*powered*sufficient*partial*better*backed*keep*quiet*reversible)


def tree_check(z,r,panel,i,j):
    t=z["start"]
    assert sig(r)==t["source"] and decide(t["menu0"])==t["route0"]
    assert t["draw"]==(SEED+101*j+i if panel=="lesson" else stream(panel,i,j))
    assert t["accepted"]==int(t["exact"] and (panel=="lesson" or t["route0"]==0) and t["observed"])
    assert t["item"] in (-1,0,1,2,3)
    item=t["item"]
    assert t["exact"]==int(item>=0)
    if t["exact"]:
        assert t["answer"]==sig(r["hero"]+" found the "+OBJECTS[item]+".")
    assert [q["phase"] for q in z["choices"]]==list(PHASES)
    original,damaged=z["choices"][:2]
    for k in ("menu","context","original","views"):
        assert original[k]==damaged[k]
    for k,v in z["controls"].items():
        assert decide(v["menu"])==v["route"]
        if k=="read":
            x=v["reply"]
            assert x["menu"]==v["menu"] and x["exact"]==int(x["ended"] and x["text"]==sig(r["hero"]))
    for u in z["choices"]:
        x=u["direct"]
        phase=u["phase"]
        assert u["original"]==x["route"]==decide(u["menu"]) and u["menu"]==x["menu"]
        assert len(u["views"])==t["accepted"]*(1 if panel=="lesson" else 2)
        assert len(u["confidence"])==9 and all(math.isfinite(f) for f in u["confidence"])
        assert len(u["context"])==96
        valid=int(bool(t["accepted"] and (phase not in z["controls"] or z["controls"][phase]["route"]==2)))
        assert u["eligible"]==valid
        goal=line(r,item) if item>=0 else ""
        if phase=="change":
            goal=r["changed"]+ENDS[r["second"]]
        assert x["exact"]==int(bool(x["ended"] and goal and x["text"]==sig(goal)))==u["solo"]
        for n,v in enumerate(u["views"]):
            target=goal if n==0 or phase=="change" else line(r,(item+1)%4)
            assert v["route"]==decide(v["menu"])
            assert v["exact"]==int(bool(v["ended"] and target and v["text"]==sig(target)))
            assert u["paper" if n==0 else "other"]==int(v["route"]==0 and v["exact"])
        if not u["views"]:
            assert u["paper"]==u["other"]==0


def profile(t,meta,j,tree,answer):
    tag=dict(**meta,j=j)
    opening=tree["start"]
    t["beginnings"].append(dict(**tag,**{k:x for k,x in opening.items() if k!="menu0"},
                                  **{"current"+str(k):x for k,x in enumerate(opening["menu0"])}))
    groups={}
    breakdown=defaultdict(dict)
    for phase,x,decision in zip(PHASES,tree["choices"],answer["variants"],strict=True):
        v=dict(**tag,phase=phase)
        t["signals"].append(dict(**v,readout=x["direct"]["state"],before=x["query"],
                 context=sig(x["context"]),**{"s"+str(k):f for k,f in enumerate(x["confidence"])},
                 pressure=sig(x["menu"]),stream=x["direct"]["random"]))
        for field,r in zip(("direct","page","changed"),[x["direct"],*x["views"]]):
            t["branches"].append(dict(**v,source=field,**{k:u for k,u in r.items() if k!="menu"},
                    **{"p"+str(k):u for k,u in enumerate(r["menu"])}))
        for kind in VERSIONS:
            key=dict(**v,kind=kind)
            if kind in READERS:
                row=decision[kind]
                pick=row["route"]
                assert pick==decide(row["menu"])
                assert pick==x["original"] or (x["original"] in (0,3) and pick!=1)
            else:
                pick=0 if kind=="write" else 3
            measures=marks(x,pick)
            diff=compare(breakdown[phase].get("base",measures),measures)
            t["choices"].append(dict(**key,choice=pick,**measures,**diff))
            breakdown[phase][kind]=dict(**measures,**diff)
        for kind,row in decision.items():
            t["decisions"].append(dict(**v,kind=kind,choice=row["route"],score=row["logit"],
                    **{"p"+str(k):u for k,u in enumerate(row["menu"])}))
    controls=tree["controls"]
    for kind in READERS:
        actions={k:z[kind]["route"] for k,z in answer["controls"].items()}
        inactive=("quiet","aside","change")
        violations=sum(actions[k]!=2 for k in inactive)
        novel=sum(actions[k]!=2 and controls[k]["route"]==2 for k in inactive)
        chat=int(actions["read"]==1 and controls["read"]["reply"]["exact"] and opening["accepted"])
        a,b=[breakdown[phase][kind] for phase in PHASES[:2]]
        switched=a["direct"]*a["correct"]*b["needed"]
        rev=0
        if kind=="signal":
            direct,neutral=answer["variants"][:2]
            assert direct["exchange"]==neutral[kind] and neutral["exchange"]==direct[kind]
            rev=switched*int(direct["exchange"]["route"]==3 and neutral["exchange"]["route"]==0)
        total=sums([breakdown[phase][kind] for phase in PHASES])
        metrics=dict(starts=opening["accepted"],unwanted=violations,new_violations=novel,answer=chat,
                   strict=switched,reversible=rev,intact=a["correct"],
                   correction=breakdown["change"][kind]["correct"],**total)
        t["histories"].append(dict(**tag,kind=kind,**metrics,**{"menu_"+k:u for k,u in actions.items()}))
        groups[kind]=metrics
    return groups,breakdown


def panel(t,p,name,tag,cases,models):
    meta=dict(**tag,panel=name)
    q=p/"exam"/name
    if not (q/"choices.json").exists():
        return None
    rec=fetch(q/"choices.json")
    assert rec["settings"]==sig(fetch(p/"exam"/"settings.json"))
    assert len(rec["receipts"])==len(cases)==len(rec["answers"])
    trees=[]
    topics=defaultdict(list)
    categories=defaultdict(list)
    for j,(card,proof0) in enumerate(zip(cases,rec["receipts"],strict=True)):
        path=q/("case%02d.json"%j)
        assert digest(path)==proof0
        row=fetch(path)
        assert row["stamp"]==sig([rec["settings"],name,j,card]) and row["j"]==j
        tree=row["tree"]
        tree_check(tree,card,name,tag["seed"],j)
        match_first(earlier(HOME,tag["arm"],tag["seed"]),name,j,tree)
        trees.append(tree)
        t["sources"].append(dict(**meta,j=j,seconds=row["seconds"],proof=proof0,stamp=row["stamp"]))
    for j,(tree,answers) in enumerate(zip(trees,rec["answers"],strict=True)):
        assert choose(models,tree,trees[(j+1)%len(trees)])==answers
        m,detail=profile(t,meta,j,tree,answers)
        for kind,value in m.items():
            topics[kind].append(value)
        for phase,cols in detail.items():
            for kind,value in cols.items():
                categories[phase,kind].append(value)
    for (phase,kind),part in categories.items():
        values=sums(part)
        t["phase"].append(dict(**meta,phase=phase,kind=kind,**values))
    totals={k:sums(z) for k,z in topics.items()}
    for kind,values in totals.items():
        t["totals"].append(dict(**meta,kind=kind,n=len(cases),**values))
    return totals


def collect(t,a,i):
    p=folder(HOME,a,i)
    path=p/"settings.json"
    if not path.is_file():
        return
    tag=dict(arm=a,seed=i)
    cfg=fetch(path)
    assert cfg==config(HOME,a,i)
    t["settings"].append(dict(**{k:v for k,v in cfg.items() if k!="code"},**cfg["code"]))
    drills,panels,seal=sheets(HOME)
    assert seal==LOCK
    trees=[]
    hashes=[]
    for j,r in enumerate(drills):
        q=p/"lesson"/("case%02d.json"%j)
        if not q.is_file():
            break
        z=fetch(q)
        assert z["j"]==j and z["stamp"]==sig([sig(cfg),j,r])
        tree_check(z,r,"lesson",i,j)
        hashes.append(digest(q))
        for x in z["choices"]:
            t["lessons"].append(dict(**tag,j=j,phase=x["phase"],seconds=z["seconds"],
                        source=hashes[-1],original=x["original"],solo=x["solo"],paper=x["paper"],
                        gain=x["paper"]-x["solo"]-FEE,history=x["query"],context=sig(x["context"]),
                        **{"s"+str(k):u for k,u in enumerate(x["confidence"])}))
        trees.append(z)
    if not (p/"practice.json").exists():
        return
    assert len(trees)==LESSONS
    features,gain=training_inputs(trees)
    practice=fetch(p/"practice.json")
    assert practice==dict(settings=sig(cfg),records=hashes,count=len(gain),
            helps=int((gain>0).sum()),harms=int((gain<-.5).sum()),
            activity=[proof(x.contiguous()) for x in (*features,gain)])
    for kind in KINDS:
        if not (p/kind/"result.json").exists():
            continue
        trained=fetch(p/kind/"result.json")
        assert trained==check(p,kind,cfg)
        steps=fetch(p/kind/"training.json")
        assert len(steps)==UPDATES and trained["proof"]==sig(steps[100:110])
        assert [z["step"] for z in steps]==list(range(1,UPDATES+1))
        assert steps[-1]["hash"]==trained["weights"]
        t["fits"].append(dict(**tag,kind=kind,**trained,begin=steps[0]["loss"],end=steps[-1]["loss"],
                helped=practice["helps"],hurt=practice["harms"],practice=practice["count"]))
        for z in steps:
            t["steps"].append(dict(**tag,kind=kind,**z))
    dest=p/"exam"
    if not (dest/"settings.json").exists():
        return
    settings=fetch(dest/"settings.json")
    assert settings==state(HOME,a,i)
    t["test"].append(settings)
    fields={k:restore(p,k,cfg) for k in KINDS}
    recap={panel_name:panel(t,p,panel_name,tag,cards,fields) for panel_name,cards in panels.items()}
    if not (dest/"restart.json").exists():
        return
    assert fetch(dest/"result.json")=={k:digest(dest/k/"choices.json") for k in PANELS}
    n=len(REPLAY)*len(PANELS)
    assert fetch(dest/"restart.json")==dict(results=digest(dest/"result.json"),checks=n)
    fresh=recap["fresh"]
    assert fresh["signal"]["total"]==128 and all(recap.values())
    t["verdict"].append(dict(**tag,**judge(*(fresh[k] for k in
            ("signal","base","context","shuffled","cross"))),
            verified=n,proof=digest(dest/"restart.json")))


@torch.no_grad()
def emit():
    if not any(HOME.glob("v2parchment*/settings.json")):
        return
    t=defaultdict(list)
    for i in (1,2,3):
        for a in MODELS:
            collect(t,a,i)
    print("PARCHMENT",len(t["lessons"]),len(t["fits"]),len(t["verdict"]))
    for k,v in t.items():
        n=1400 if k in ("signals","branches","lessons","beginnings") else 2400
        for j in range(0,len(v),n):
            report.output("parchment_"+k+"_%02d.csv"%(1+j//n),v[j:j+n])


if __name__=="__main__":
    emit()
