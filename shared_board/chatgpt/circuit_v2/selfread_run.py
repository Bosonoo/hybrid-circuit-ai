"""SELFREAD. Freeze and fork the actual notebook writer. No input from the examiner."""
from pathlib import Path
import argparse
import sys
import time
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from selfread_cases import ASK,screen,cases,pairs,sig,EXAMS,SIZE
from relevance_fit import load_actor,MODELS,save,digest,read
from relevance_run import start,inputs,timing,fingerprint,first,confidence,replay,trace,record
from notepad_desk import Reading,scene,line,picture,THRESHOLD
from notepad_course import visible
from notepad_cell import STEPS
from consult_cell import currents
from coda_scores import correct,flow

VARIANT="lasting"


def folder(root,arm,i):
    return root/("v2selfread"+arm+str(i))


def settings(base,stamp):
    return dict(upstream=sig(base),bank=VARIANT,challenge=stamp,
             threshold=THRESHOLD,sensors=STEPS,code={k:digest(Path(__file__).with_name(k+".py"))
             for k in ("selfread_cases","selfread_run","relevance_run","relevance_cell",
                       "consult_cell","notepad_desk","lookback_run")})


def choice(prob):
    return int(prob.argmax()) if float(prob.max())>=THRESHOLD else 2


def replace(features,other):
    # The menu has no access to another actor's answer or target.
    assert features.shape==other.shape
    return torch.cat((features[:,:-STEPS],other[:,-STEPS:]),-1)


def vary(net,item,source):
    old,fields,words,memory,ref=item
    features=replace(fields,source[1])
    changed,_=net.context.advance(old,features,words,memory)
    prob=changed.softmax(-1)[0]
    if item is source:
        assert torch.equal(prob,ref)
    return choice(prob),prob.tolist()


def load_prior(home,actor,bank,base,r):
    j=r["index"]
    file=home/("open%02d.json"%j)
    assert file.exists()
    at,text,key=start(home,actor,bank,r,base)
    entries=read(file)["entries"]
    wrote=flow(entries,"intro")*correct(entries,"write",r["origin"])
    if wrote:
        assert text==r["origin"] and at is not None
    return at,text,key,wrote


def measure(actor,bank,case,at,doc,other,r):
    readout=first(actor,bank,case,replay(at),doc,"check")
    hidden=first(actor,bank,case,replay(at),other,"check")
    assert readout.first==hidden.first and torch.equal(readout.light,hidden.light)
    assert fingerprint(readout.page)==fingerprint(hidden.page) and readout.first>=0
    h=readout.page.language
    want=r["origin"]
    # Only this diagnostic branch sees both consequences. The actor still
    # starts at the earlier state, without either forecast or the answers.
    direct=confidence(actor,h,want)
    spec=scene(case,"check")
    raw=visible(actor,bank,spec,case["check"],False)
    frame=Reading(bank,spec,case["check"],doc,cursor=at[1]).frame()
    assert np.array_equal(line(actor.w,frame,68),raw)
    offer={}
    try:
        bits=visible(actor,bank,spec,doc,True)
        _,new=actor.net.scan(bits,h,True)
        offer=confidence(actor,new,want)
    except ValueError as error:
        if str(error)!="unsupported word count":
            raise
    spine=at[0].language
    old,_,_,signal=currents(actor.net,raw,spine[:-1],False)
    ids=torch.tensor([list(actor.port.encode(raw))],dtype=torch.long)
    item=(old,signal,ids,spine[-1][0],readout.light)
    a,p=vary(actor.net,item,item)
    assert a==readout.first
    return dict(image=picture(frame),choice=a,route=p,direct=direct,offered=offer,
             strength=signal[0,-STEPS:].tolist()),item


def run_one(dest,case,actor,bank,at,doc,twin,r,tag,cfg):
    file=dest/(tag+".json")
    before=fingerprint(at[0])
    t=time.monotonic()
    rec,item=measure(actor,bank,case,at,doc,twin,r)
    if not file.exists():
        steps={}
        timing(steps,"own",actor,bank,case,at,doc,twin)
        current,moves,_=steps["own"]
        assert current["initial"]==rec["route"] and current["visible"]==rec["image"]
        assert current["first"]==rec["choice"] and current["before"]==before
        if current["page_calls"]:
            n=current["appeared"]
            assert n>=0
            for alias in ("own_empty","own_twin"):
                entry,motion,_=steps[alias]
                assert entry["appeared"]==n and entry["visible"]==rec["image"]
                assert np.array_equal(motion[:n],moves[:n])
        save(file,dict(setup=cfg,probe=rec,seconds=time.monotonic()-t,
                     **record(dest,tag,steps)))
    assert fingerprint(at[0])==before
    old=read(file)
    assert old["setup"]==cfg and old["probe"]==rec
    return rec,item,digest(file)


def tally(j,good,probe):
    return dict(j=j,eligible=good,image=probe.get("image",""),
            direct=probe.get("direct",{}).get("exact",0),
            offered=probe.get("offered",{}).get("exact",0))


@torch.no_grad()
def run(root,arm,i):
    home,actor,bank,config,trained,exam,_=load_actor(root,arm,i,VARIANT)
    source=home/"desk"
    base=inputs(config,trained,VARIANT)
    assert read(source/"settings.json")==base
    assert digest(source/"result.json")==read(source/"restart.json")["result"]
    frozen,stamp=cases()
    assert exam==frozen
    out=folder(root,arm,i)
    out.mkdir(exist_ok=True)
    setup=settings(base,stamp)
    save(out/"settings.json",setup)
    proofs={}
    for p in EXAMS:
        desk=source/p
        rows=frozen[p]
        visits=[load_prior(desk,actor,bank,base,r) for r in rows]
        for q in range(len(ASK)):
            loc=out/(p+str(q))
            loc.mkdir(exist_ok=True)
            dest=loc/"result.json"
            if dest.exists():
                assert read(dest)["setup"]==sig(setup)
                proofs[loc.name]=digest(dest)
                continue
            queue=[]
            traces={}
            receipts=[]
            spec=screen(q)
            for j,r in enumerate(rows):
                at,doc,key,good=visits[j]
                _,twin,peer,_=visits[j^1]
                probe={}
                stamp=dict(old=key,twin=peer,settings=sig(setup),j=j,panel=p,question=q)
                if at is not None:
                    # Use the simulator's ordinary default start for all
                    # hands at this question. Keep every recurrent tensor.
                    at=(at[0],None)
                    probe,traces[j],code=run_one(loc,spec,actor,bank,at,doc,twin,r,
                                                   "v%02d"%j,stamp)
                    receipts.append(code)
                else:
                    assert not good
                    receipts.append("")
                queue.append(tally(j,good,probe))
            paired=[]
            for a,b in pairs(queue):
                x,y=traces[a],traces[b]
                m,p1=vary(actor.net,x,y)
                n,p2=vary(actor.net,y,x)
                paired.append(dict(a=a,b=b,swap_a=m,swap_b=n,prob_a=p1,prob_b=p2))
            save(dest,dict(setup=sig(setup),queue=queue,receipts=receipts,pairs=paired))
            proofs[loc.name]=digest(dest)
            print(arm,i,p,q,len(queue),len(paired),flush=True)
    save(out/"result.json",dict(setup=sig(setup),proofs=proofs))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=MODELS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    a=cli.parse_args()
    run(a.root,a.arm,a.seed)
