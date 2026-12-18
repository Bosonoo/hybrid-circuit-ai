"""Evaluate both frozen checkpoints on generated continuations, without teacher forcing.

No visible owner pane or actuators are tested here. Each fork starts from
an unchanged copy of the named interaction, without replacing any links.
"""
import argparse
import json
import time
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
from checks import retention
from fit_mature import parent_check
import quill_world as q
import recall_test as r
import release
from trainer import now
from visit_full import fp


def tasks(family):
    dw=release.legacy().dw
    held=q.catalog()[1]
    if family=="five":
        return "teacher",1,held[-1],"middle"
    if family=="transfer":
        return "friend",1,held[0],"right"
    original=next(x for x in dw.PICTURES if q.picture(x)[0][0]==r.PICTURE)
    assert q.picture(original)[1][1]==r.DRAW
    return "dog",0,original,"left"


def examine(model,family):
    if family=="short":
        names=r.NAMES
        other=[names[k] for k in r.OTHER]
        slices=[("familiar",slice(0,r.N)),("unfamiliar",slice(r.N,2*r.N))]
    else:
        names=q.FIVE if family=="five" else q.LONG
        other=names[1:]+names[:1]
        slices=[(family,slice(None))]
    n=len(names)
    subject,form,code,side=tasks(family)
    ink,draw=q.picture(code)
    cup,where=q.ball(side)
    normal=q.question(names,subject,form)
    corrected=q.question(other,subject,form)
    panels=[]
    details=[]
    def advance(prior,turns,label,old=None):
        if isinstance(turns,tuple):
            turns=[turns]*n
        prompt,wanted=zip(*turns,strict=True)
        after,said=r.turn(model,prior,prompt)
        for part,index in slices:
            rows=[]
            for j in list(range(n))[index]:
                exact=said[j]==wanted[j]
                rows.append(dict(part=part,name=names[j],other=other[j],test=label,prompt=prompt[j],
                      wanted=wanted[j],answer=said[j],exact=exact,blank=said[j] in ("","I don't know."),
                      prior=bool(old and said[j]==old[j][1]),
                      wrong_steps=label.endswith("drawing") and not exact
                         and wanted[j].split(": ")[-1]!=said[j].split(": ")[-1]))
            details.extend(rows)
            panels.append(dict(part=part,test=label,n=len(rows),
                 **{k:sum(z[k] for z in rows) for k in ("exact","blank","prior","wrong_steps")}))
        return after
    hello=advance(model.initial(n),q.PREFIX,"greeting")
    early=advance(hello,q.tell(names,subject,form),"tell")
    advance(early,normal,"immediate")
    for prefix,start,ask in (("",early,normal),
                  ("corrected_",advance(early,q.tell(other,subject,form,True),"correction"),corrected)):
        if prefix:
            advance(start,ask,"corrected_immediate",normal)
        scene=advance(start,ink,prefix+"describe")
        late=advance(scene,cup,prefix+"cup")
        advance(late,ask,prefix+"late",normal if prefix else None)
        advance(late,draw,prefix+"drawing")
        advance(late,where,prefix+"ball")
    return dict(rows=details,panels=panels,subject=subject,code=list(code),side=side)


def verdict(arms,fixtures):
    def by(rows):
        return {(r["part"],r["test"]):r["exact"] for r in rows}
    parent=by(arms["parent"])
    fit=by(arms["fit"])
    assert parent.keys()==fit.keys()
    failed=[]
    for (part,label),right in fit.items():
        minimum=None
        if part=="familiar" and label in ("immediate","late","corrected_late","drawing",
                                          "ball","corrected_ball","corrected_drawing"):
            minimum=13
        if part=="long" and label in ("late","corrected_late"):
            minimum=7
        if minimum is not None and right<minimum:
            failed.append([part,label,"floor",right,minimum])
        previous=parent[(part,label)]
        if right+1<previous:
            failed.append([part,label,"loss",previous,right])
    recovered=fit[("familiar","late")]-parent[("familiar","late")]
    if fixtures["fit"]["seed"]==2 and recovered<4:
        failed.append(["familiar","late","gain",recovered,4])
    lost=[i for i,(x,y) in enumerate(zip(fixtures["parent"]["good"],fixtures["fit"]["good"],strict=True)) if x and not y]
    return dict(gain=recovered,failed=failed,lost=lost,passed=not failed and not lost)


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    label=a.checkpoint.split("/")[0]
    stage=json.loads((ck.private(label)/"settings.json").read_bytes())["stage"].removeprefix("rehearse_")
    assert stage in ("quill","nib")
    source=parent_check(a.checkpoint,stage+".json")
    seed=source["seed"]
    wanted=json.loads((release.HOME/"release.json").read_bytes())["fixtures"][seed-1]["wanted"]
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    inputs={"parent":source["checkpoint_parent"],"fit":a.checkpoint}
    meta=dict(seed=seed,inputs=inputs,digest={k:fp(p) for k,p in inputs.items()},
            device="cpu",updates=0,usd=0.,os_input=False,privileged="direct characters",cap=r.CAP)
    assert meta["digest"]["parent"]==source["source"]
    ck.record(folder/"settings.json",dict(**meta,sources=ck.source(),at=now()))
    fixtures={}
    arms={}
    for key,path in inputs.items():
        start=time.perf_counter()
        net,d=assembly.load(path,"cpu")
        assert seed==net.core.seed
        release.legacy().cl.FAST["on"]=False
        base=retention(net,seed)
        base.update(good=[x==y for x,y in zip(base["answers"],wanted,strict=True)])
        assert sum(base["good"])==base["correct"] and len(wanted)==12
        if key=="parent":
            assert base["same"]==12
        fixtures[key]=base
        ck.record(folder/(key+"_fixture.json"),base)
        panels=[]
        for family in ("short","long","transfer"):
            rows=examine(net.core,family)
            ck.record(folder/(key+"_"+family+".json"),dict(**rows,elapsed=time.perf_counter()-start))
            panels.extend(rows["panels"])
            print(seed,key,family,[(p["part"],p["test"],p["exact"]) for p in rows["panels"]
                    if p["test"] in ("late","corrected_late","drawing")],flush=True)
        arms[key]=panels
        assert all(torch.equal(net.state_dict()[k],v) for k,v in d["model"].items())
        del net,d
    result=verdict(arms,fixtures)
    ck.record(folder/"verdict.json",result)
    print(seed,result,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    run(p.parse_args())
