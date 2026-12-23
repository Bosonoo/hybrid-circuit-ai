"""Recover every outcome and preregistered gate from two separate processes."""
from pathlib import Path
from collections import defaultdict
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import wishbone_visit as study
import wishbone_grade as g
from wishbone_visit import fit,c,w,d,root,cell

H=report.DATA


def outcomes(truth):
    ok=truth[:,:,3:]>=0
    assert np.all(ok==ok[:,:,0:1])
    return np.concatenate((truth[:,:,1:3],ok[:,:,0:1],np.where(ok,truth[:,:,3:],0)),axis=2).astype(np.uint8)


def trial(t,i):
    p=Path("v2wishbone"+str(i))
    if not (H/p/"deck.json").is_file():return
    def read(a):
        f=p/(a+".json")
        content=report.read(f)
        return content,report.FILES[f.as_posix()]
    deck,source=read("deck")
    assert deck["files"]==d.code() and deck["seed"]==i and not deck["shared"]
    assert deck["binary"]==w.digest(H/p/"inputs.npz")
    assert g.BRANCH==study.BRANCH and g.SOURCES==c.SOURCES and g.FORM==c.story.FORMS
    assert deck["test"]==w.stamp(list(c.tests()))and deck["desk"]==w.stamp(list(c.supplementary()))
    t["decks"].append(dict(seed=i,source=source,code=w.stamp(deck["files"]),overlap=w.stamp(deck["overlap"]),
        **{k:deck[k]for k in ("forms","fitted","unique","shared","pieces","rehearsed","width","parent","test","exposure",
                    "past","earlier","desk","binary","alphabet")},**{"position"+str(n):q for n,q in enumerate(deck["overlap"])}))
    if not (H/p/"fit.json").is_file():return
    learn,learnid=read("fit")
    if not (H/p/"replay.json").is_file():return
    relive,otherid=read("replay")
    assert learn["proof"]==relive["proof"]
    proof=learn["proof"]
    assert proof["dataset"]==source and proof["code"]==fit.files()
    for arm in cell.ARMS:
        m,identity=read(arm)
        assert proof["arms"][arm]==identity and m["code"]==fit.files()
        u=m["fit"]
        assert u["final"]==w.digest(H/p/(arm+".f32"))and len(u["steps"])==c.UPDATES
        t["fits"].append(dict(seed=i,arm=arm,origin=learnid,replay=otherid,training=identity,start=u["start"],
               final=u["final"],parameters=u["num"],steps=len(u["steps"]),batch=proof["batch"],rate=proof["rate"],
               clip=proof["clip"],elapsed=learn["seconds"][arm],again=relive["seconds"][arm],version=proof["version"]))
        for j,row in enumerate(u["steps"],1):
            t["steps"].append(dict(seed=i,arm=arm,step=j,**dict(zip(
                ("rule","speech","fact","past","norm","lexical","read","permission","incoming"),row,strict=True))))
    if not (H/p/"again.json").is_file():return
    result,firstid=read("exam")
    replay,lastid=read("again")
    test=result["proof"]
    assert test==replay["proof"] and test["files"]==study.code() and test["sources"]==source
    assert test["groups"]==deck["test"]and test["controls"]==deck["desk"]
    with np.load(H/p/"inputs.npz",allow_pickle=False)as x:
        gold=outcomes(x["visits"])
        reference=x["reference"][:,1].astype(np.uint8)
        desk=outcomes(x["control"][:,None,:])
    assert gold.shape==(2304,7,6)
    for arm in cell.ARMS:
        key=dict(seed=i,arm=arm)
        v,digest=read(arm+"_measure")
        assert v["seed"]==i and v["arm"]==arm and test["trials"][arm]==digest
        assert v["model"]==w.digest(H/p/(arm+".f32"))
        assert v["snapshot"]==w.digest(H/p/(arm+"_question.npz"))
        parent=Path("v2penrestr"+str(i))/(("rc"if arm in ("carry","renew")else arm)+".json")
        report.read(parent)
        assert report.FILES[parent.as_posix()]==v["ancestor"]
        a=v["gaps"]
        gap=not any(z["logits"]>1.e-4 or z["flips"] for z in a.values())
        for tag,notes in a.items():t["compare"].append(dict(**key,part=tag,**notes))
        t["verified"].append(dict(**key,source=digest,exam=firstid,again=lastid,model=v["model"],parent=v["ancestor"],
                 files=w.stamp(test["files"]),restart=v["snapshot"],elapsed=result["seconds"][arm],
                 repeat=replay["seconds"][arm],revision=float(np.mean(v["effort"])),gap=int(gap)))
        # Coded values are only role indices and class choices, never answer or input tokens.
        lead=g.decode(v["lead"]).reshape(-1,3,6)
        end={z:g.decode(v["answers"][z]).reshape(-1,4,6)for z in g.BRANCH}
        for b in range(0,len(gold),48):
            s=slice(b,b+48)
            t["groups"].append(dict(**key,offset=b,target=gold[s].tobytes().hex(),before=lead[s].tobytes().hex(),
                    **{k:r[s].tobytes().hex()for k,r in end.items()}))
        if arm=="renew":assert all(np.array_equal(r,end["live"])for r in end.values())
        q=g.panels(gold,lead,end)
        for row in q:t["panels"].append(dict(**key,**row))
        previous=g.decode(v["previous"],1).ravel()
        got=g.decode(v["past"],1).ravel()
        before=g.earlier(reference,previous,got)
        for row in before:t["earlier"].append(dict(**key,**row))
        t["reference"].append(dict(**key,target=reference.tobytes().hex(),prior=v["previous"],current=v["past"]))
        now=g.decode(v["desk"])
        t["controls"].append(dict(**key,desired=desk.tobytes().hex(),actual=v["desk"],n=len(now),
            speech=int((desk[:,0,1]==now[:,1]).sum()),quiet=int(((desk[:,0,1]==0)&(now[:,1]!=0)).sum())))
        t["decision"].append(dict(**key,**g.decision(q,before,gap)))
    for branch in ("carry","renew"):
        z=[a for a in t["fits"]if a["seed"]==i and a["arm"]==branch]
        assert len(z)==1
        if branch=="carry":start=z[0]["start"]
        else:assert z[0]["start"]==start
    for source in g.SOURCES:
        for form in g.FORM:
            x,y=[v for v in t["panels"]if v["seed"]==i and v["source"]==source and v["form"]==form and
                   v["arm"]in ("carry","renew")and v["branch"]=="live"]
            assert x["arm"]=="carry"and y["arm"]=="renew"
            t["difference"].append(dict(seed=i,source=source,form=form,n=96,carry=x["whole"],
                renew=y["whole"],gain=x["whole"]-y["whole"],enough=int(x["whole"]-y["whole"]>=10)))


def emit():
    t=defaultdict(list)
    for i in (1,2,3):trial(t,i)
    for k,v in t.items():
        n=60 if k=="groups"else 16 if k=="reference"else 800
        for j in range(0,len(v),n):report.output("wishbone_%s_%02d.csv"%(k,j//n+1),v[j:j+n])
    print("WISHBONE",{k:len(v)for k,v in t.items()})


if __name__=="__main__":emit()
