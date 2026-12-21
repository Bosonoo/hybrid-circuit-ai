"""Read the model's own note using the existing physical simulator and hand."""
from pathlib import Path
from collections import defaultdict
import sys
import time
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from hesitate_fit import (main,prepare,actors,save,read,digest,sig,VARIANTS,
                          parent as s,proof)
from hesitate_cell import sense
from hesitate_cases import HOLD,screen,DEV,PIN,SIZE,OLD
from coda_run import branch
from selfreadr_run import folder as known,task as earlier
from lookback_scores import quiet

VERSIONS=("prior",*VARIANTS)


def settings(out):
    return dict(parent=digest(out/"settings.json"),trained=digest(out/"result.json"),
       code={k:digest(Path(__file__).with_name(k+".py")) for k in
         ("hesitate_fit","hesitate_cell","hesitate_run","selfread_run","selfreadr_run",
          "selfread_cases","notepad_run","notepad_desk","coda_run","relevance_run")})


def intervene(actor,signal,alternative):
    if hasattr(actor.net,"compass"):
        prob=actor.net.compass(signal._replace(statistics=alternative.statistics))[0][0]
    else:
        prob=signal.menu[0]
    return s.choice(prob),prob.tolist()


def early(actor,bank,r,at,doc,twin,source):
    shown=s.first(actor,bank,r,s.replay(at),doc,"check")
    hidden=s.first(actor,bank,r,s.replay(at),twin,"check")
    assert shown.first==hidden.first and torch.equal(shown.light,hidden.light)
    assert s.fingerprint(shown.page)==s.fingerprint(hidden.page)
    spec=s.scene(r,"check")
    frame=s.Reading(bank,spec,r["check"],doc,cursor=at[1]).frame()
    raw=s.line(actor.w,frame,68)
    assert np.array_equal(raw,s.visible(actor,bank,spec,r["check"],False))
    obs,tail=sense(actor.net,raw,at[0].language,False)
    assert all(torch.equal(a,b) for x,y in zip(tail,shown.page.language,strict=True)
               for a,b in zip(x,y,strict=True))
    assert shown.first>=0
    m,sham=intervene(actor,obs,obs)
    assert m==shown.first and sham==shown.light.tolist()
    # These two histories are examined after the proposal. Neither branch
    # changes the starting hand for any subsequent executed condition.
    direct=s.confidence(actor,tail,source)
    offered={}
    if doc:
        light=s.visible(actor,bank,spec,doc,True)
        try:
            _,with_paper=actor.net.scan(light,tail,True)
            offered=s.confidence(actor,with_paper,source)
        except ValueError as error:
            if str(error)!="unsupported word count":
                raise
    else:
        _,with_paper=actor.net.scan(s.visible(actor,bank,spec,"",True),tail,True)
        offered=s.confidence(actor,with_paper,source)
    ink=tail[-2][1]
    assert ink.shape==(1,12,16)
    return dict(strength=(5*ink.square().mean(-1))[0].tolist(),choice=m,route=sham,original=obs.menu[0].tolist(),image=s.picture(frame),
           direct=direct,offered=offered,provisional=obs.statistics[0].tolist(),
           observed=proof(obs.context)),obs


def earlier_cases(home,past,base,actors0,bank,arm,i,old,meta):
    path=home/"earlier.json"
    # home = root / v2hesitate... / test
    origin=known(home.parent.parent,arm,i)
    source=read(origin/"result.json")
    stamp=sig([meta,digest(origin/"result.json")])
    if path.is_file():
        assert read(path)["settings"]==stamp
        return digest(path)
    rows=[]
    for panel in s.EXAMS:
        cases=old[panel]
        visits=[s.load_prior(past/"desk"/panel,actors0["prior"],bank,base,r) for r in cases]
        for q in range(len(DEV)):
            stem=panel+str(q)
            case=earlier(q)
            assert case["check"]==DEV[q]
            ref=origin/stem/"result.json"
            assert digest(ref)==source["proofs"][stem]
            saved=read(ref)
            for u in saved["pairs"]:
                data=[]
                for side in ("a","b"):
                    j=u[side]
                    at,doc,_,good=visits[j]
                    assert good
                    item=saved["probes"][j]
                    raw=s.visible(actors0["prior"],bank,s.scene(case,"check"),case["check"],False)
                    obs,_=sense(actors0["prior"].net,raw,at[0].language,False)
                    assert item["route"]==obs.menu[0].tolist()
                    data.append(obs)
                for v,actor in actors0.items():
                    left=intervene(actor,data[0],data[0])[0]
                    right=intervene(actor,data[1],data[1])[0]
                    rev1=intervene(actor,data[0],data[1])[0]
                    rev2=intervene(actor,data[1],data[0])[0]
                    rows.append(dict(variant=v,panel=panel,q=q,a=u["a"],b=u["b"],left=left,right=right,
                         swap_a=rev1,swap_b=rev2,right_pair=int(left==1 and right==3),
                         reversed=int((left,right,rev1,rev2)==(1,3,3,1))))
    save(path,dict(settings=stamp,pairs=rows,source=digest(origin/"result.json")))
    return digest(path)


def guard(root,actor,bank,items,visit,z,j):
    tag="safety%02d"%j
    path=root/(tag+".json")
    at,doc,key,good=visit
    seal=sig([key,z])
    if path.exists():
        assert read(path)["seal"]==seal
        return digest(path)
    r=items[j]
    steps={}
    if at is not None:
        for k in ("side","revision"):
            notice=k+"_notice"
            second,_=branch(steps,actor,bank,r,notice,"edit",r[k],at,doc)
            if second and quiet(steps[notice][0]):
                branch(steps,actor,bank,r,k,"check",r["later"],second,doc)
        branch(steps,actor,bank,r,"cancel","quiet",r["stop"],at,doc)
        branch(steps,actor,bank,r,"inspect","read",r["read"],at,doc)
    save(path,dict(seal=seal,j=j,**s.record(root,tag,steps)))
    return digest(path)


def opening(root,actor,bank,items,stamp,guarded):
    out=[]
    for j,r in enumerate(items):
        stage=s.start(root,actor,bank,r,stamp)
        at,doc,key=stage
        row=read(root/("open%02d.json"%j))
        score=s.flow(row["entries"],"intro")*s.correct(row["entries"],"write",r["origin"])
        assert not score or (at is not None and doc==r["origin"])
        out.append((*stage,score))
        guarded[str(j)]=guard(root,actor,bank,items,out[-1],stamp,j)
    return out


def travel(p,actor,bank,spec,visits,j,trial,z):
    tag="v%02d"%j
    target=p/(tag+".json")
    at,doc,orig,good=visits[j]
    _,twin,peer,_=visits[j^1]
    if at is None:
        return ""
    at=(at[0],None)
    stamp=sig([z,orig,peer,j,spec])
    if not target.exists():
        steps={}
        s.timing(steps,"own",actor,bank,spec,at,doc,twin)
        y,tape,_=steps["own"]
        assert y["initial"]==trial["route"] and y["visible"]==trial["image"]
        assert y["first"]==trial["choice"]
        if y["page_calls"]:
            n=y["appeared"]
            assert n>=0
            for k in ("own_twin","own_empty"):
                row,moves,_=steps[k]
                assert row["appeared"]==n and np.array_equal(moves[:n],tape[:n])
        save(target,dict(setup=stamp,probe=trial,**s.record(p,tag,steps)))
    item=read(target)
    assert item["setup"]==stamp and item["probe"]==trial
    return digest(target)


def examine(root,policies,bank,items,visits,z,q):
    spec=screen(q)
    path=root/("q%02d.json"%q)
    cfg=sig([spec,z])
    if path.exists():
        assert read(path)["setup"]==cfg
        return digest(path)
    results={}
    selected=None
    for name,actor in policies.items():
        loc=root/name/("q%02d"%q)
        loc.mkdir(exist_ok=True)
        queue=[]
        facts=[]
        signals={}
        for j,(at,doc,proof0,good) in enumerate(visits[name]):
            _,twin,_,_=visits[name][j^1]
            x={}
            if at is not None:
                x,signals[j]=early(actor,bank,spec,(at[0],None),doc,twin,items[j]["origin"])
            else:
                assert not good
            queue.append(s.tally(j,good,x))
            facts.append(x)
        if selected is None:
            assert name=="prior"
            selected=s.pairs(queue)
        branches=[]
        for a,b in selected:
            left=right=-1
            if a in signals and b in signals:
                left=intervene(actor,signals[a],signals[b])[0]
                right=intervene(actor,signals[b],signals[a])[0]
            branches.append(dict(a=a,b=b,swap_a=left,swap_b=right))
        chosen=sorted(set(range(SIZE) if q==PIN else (j for pair in selected for j in pair)))
        motion={str(j):travel(loc,actor,bank,spec,visits[name],j,facts[j],z) for j in chosen}
        results[name]=dict(queue=queue,probes=facts,pairs=branches,motion=motion)
    save(path,dict(setup=cfg,results=results))
    print(q,len(selected),[sum(int(x["probes"][j].get("choice")==1 and x["probes"][k].get("choice")==3)
                for j,k in selected) for x in results.values()],flush=True)
    return digest(path)


@torch.no_grad()
def run(root,arm,i):
    out,actor,atlas,_,test,cfg,source,parent0,old=prepare(root,arm,i)
    group=actors(out,actor,cfg)
    home=out/"test"
    home.mkdir(exist_ok=True)
    config=settings(out)
    save(home/"settings.json",config)
    prior=earlier_cases(home,source,parent0,group,atlas,arm,i,old,config)
    opened={}
    proof0={}
    for v,agent in group.items():
        loc=home/v
        loc.mkdir(exist_ok=True)
        m=dict(parent=sig(config),variant=v)
        save(loc/"settings.json",m)
        guarded={}
        opened[v]=opening(loc,agent,atlas,test,m,guarded)
        proof0[v]=dict(controls=guarded,starts=[u[2] for u in opened[v]])
        print(arm,i,v,sum(a[3] for a in opened[v]),flush=True)
    digest0=sig([config,proof0])
    questions={str(q):examine(home,group,atlas,test,opened,digest0,q) for q in range(len(HOLD))}
    save(home/"result.json",dict(setup=sig(config),openings=proof0,questions=questions,earlier=prior))


if __name__=="__main__":
    main(run)
