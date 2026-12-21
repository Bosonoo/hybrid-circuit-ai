"""RANGE. Check each replay and report the numerical findings without the text."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from range_read import from_run
from range_run import (config,folder,parent,read,MODELS,VARIANTS,TRIALS,digest,sig,
                       policy,deck,line,LOCK)
from ownvoice_run import folder as probe
from earmark_scores import strict,aggregate

HOME=report.DATA


def fetch(path):
    return report.read(path.relative_to(HOME))


def guided(t,tag,item,doc):
    j=doc["err"]
    steps=doc["guided"]
    assert 1<=len(steps)<=12 and sum(x["effort"] for x in steps)==steps[-1]["effort"]==1
    assert sum(x["lp"] for x in steps)==doc["native"][item]
    assert sum(x["lq"] for x in steps)==doc["cooled"][item]
    assert len(doc["native"])==len(doc["cooled"])==4
    assert doc["rank"]==1+sum(x>doc["native"][item] for x in doc["native"])
    assert doc["preferred"]==int(doc["margin"]>1.e-8)
    assert doc["all_top"]==int(all(x["winner_right"] for x in steps))
    assert (j<0)==(doc["stage"]=="exact")
    for z in steps:
        assert z["rank"]>=1 and 0<=z["j"]<12 and 0<=z["sample"]<=1 and z["ties"]>=1
        t["ranks"].append(dict(**tag,step=z["j"],error=int(z["j"]==j),
                                     **{k:x for k,x in z.items() if k!="j"}))
    t["likelihood"].append(dict(**tag,**{k:x for k,x in doc.items() if k not in ("guided","native","cooled")},
       **{"native"+str(k):z for k,z in enumerate(doc["native"])},
       **{"cooled"+str(k):z for k,z in enumerate(doc["cooled"])},
       length=len(steps),original=item,expected=doc["native"][item],average=doc["native"][item]/len(steps)))


def visit(t,r,tag,history,trial):
    start=history["first"]
    ok=start["accepted"]
    item=start["item"] if ok else -1
    assert (ok,item)==(trial["accepted"],trial["item"])
    out={}
    for k in VARIANTS:
        z=trial["comparisons"][k]
        a=z["direct"]["answer"]
        assert a==history["models"][k]["direct"]
        rows={}
        for branch,sub in z.items():
            answer=sub["answer"]
            expected=(item+1)%4 if branch=="changed" else start["item"]
            v=line(r,expected) if expected>=0 else None
            score=ok*strict(answer,0,v)
            rows[branch]=score
            t["proposals"].append(dict(**tag,writer=k,branch=branch,accepted=ok,goal=expected,
                  route=answer["route"],score=score,whole=answer["exact"],stop=answer["ended"],
                  **sub["info"],reply=answer["text"],contact=answer["first"]))
        direct=rows["direct"]
        known=rows["familiar"]
        u=dict(usable=ok,now=direct,known=known,repair=max(0,known-direct),spoil=max(0,direct-known),
               exact=ok*a["exact"],name=ok*z["direct"]["info"]["name"],wait=int(a["route"]==2),
               route=int(a["route"]==0),missing=ok*(1-a["exact"]),unstopped=ok*(1-a["ended"]))
        if k=="linked":
            u.update(page=rows.get("page",0),changed=rows.get("changed",0),
                    both=rows.get("page",0)*rows.get("changed",0),
                    saved=max(0,rows.get("page",0)-direct),hurt=max(0,direct-rows.get("page",0)))
        extras=("name","transition","action","stop","length")
        h={s:0 for s in extras}
        late=whole=sample=best=ended=0
        if ok:
            diag=z["direct"]["trace"]
            guided(t,dict(**tag,writer=k),item,diag)
            whole=diag["preferred"]
            sample=diag["sampling_only"]
            best=diag["all_top"]
            ended=diag["premature"]
            if not a["exact"]:
                h[diag["stage"]]+=1
                late=z["direct"]["info"]["name"]
        u.update({"miss_"+s:count for s,count in h.items()})
        u.update(after_name=late,preferred=whole,only_sampling=sample,greedy=best,too_early=ended)
        out[k]=u
    return out


def evaluate(t,a,i):
    tag=dict(arm=a,seed=i)
    p=probe(HOME,a,i)
    if (p/"result.json").exists():
        table,details,decision=from_run(p,fetch)
        t["scales"].extend(dict(**tag,**x) for x in table)
        t["individual"].extend(dict(**tag,**x) for x in details)
        t["flat"].append(dict(**tag,**decision,source=digest(p/"result.json")))
    q=folder(HOME,a,i)
    if not (q/"settings.json").exists():
        return
    cfg=fetch(q/"settings.json")
    assert cfg==config(HOME,a,i)
    t["settings"].append(dict(**{k:v for k,v in cfg.items() if k!="programs"},**cfg["programs"]))
    base=parent(HOME,a,i)/"answers"
    prior=fetch(base/"result.json")
    _,test,signature=deck(HOME)
    assert sig(signature)==LOCK
    marks=[]
    group=[]
    for j,r in enumerate(test):
        path=q/("case%02d.json"%j)
        if not path.exists():
            continue
        doc=fetch(path)
        earlier=base/path.name
        assert doc["j"]==j and doc["setup"]==sig(cfg) and doc["seconds"]>0
        assert doc["source"]==prior["reports"][j]==digest(earlier)
        marks.append(digest(path))
        t["sources"].append(dict(**tag,j=j,seconds=doc["seconds"],receipt=marks[-1],source=doc["source"]))
        history=fetch(earlier)["samples"]
        assert len(doc["rows"])==2
        for b,trial in enumerate(doc["rows"]):
            group.append(visit(t,r,dict(**tag,j=j,b=b),history[b],trial))
    if not (q/"result.json").is_file():
        return
    assert len(group)==2*TRIALS and fetch(q/"result.json")==dict(setup=sig(cfg),sources=marks)
    for k in VARIANTS:
        numbers=aggregate([x[k] for x in group])
        t["counts"].append(dict(**tag,writer=k,**numbers))
        if k=="linked":
            x=numbers
            t["decision"].append(dict(**tag,
                 wording=int(x["known"]-x["now"]>=8),
                 paper=int(x["page"]>=24 and x["changed"]>=20),
                 late=int(2*x["after_name"]>x["missing"]),source=digest(q/"result.json")))


def emit():
    t=defaultdict(list)
    for i in (1,2,3):
        for a in MODELS:
            evaluate(t,a,i)
    print("RANGE",len(t["flat"]),len(t["decision"]))
    for k,v in t.items():
        # The variant with extra page fields is not necessarily first.
        names=list(dict.fromkeys(key for row in v for key in row))
        values=[{key:row.get(key,"") for key in names} for row in v]
        n=1800
        for j in range(0,len(v),n):
            report.output("range_"+k+"_%02d.csv"%(1+j//n),values[j:j+n])


if __name__=="__main__":
    emit()
