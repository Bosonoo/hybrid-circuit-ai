"""Test all four policies on the same future and on the original core tasks."""
import argparse
import sys
import time
import json
from pathlib import Path
import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import parcel_world as w
from parcel_train import setup
from stay_run import CHECKS,ask,row
from diode_train import base,mounted,digest,TYPES
from diode_world import SEED,panel


def language():
    return [(kind,*[torch.from_numpy(v) for v in w.token_deck(w.deck(kind))]) for kind in w.TRAIN]


def core(model,history):
    results=[]
    for task,x,y in history:
        st,_=model.advance(x[:,:-3],model.start(len(x)))
        reply=ask(model,st,x[:,-3:])
        match=(reply==y).all(-1)
        results.append(dict(task=task,complete=int(match.reshape(-1,6).all(-1).sum()),
                        names=int(match.sum()),kept=int(match[:,2].sum()),n=len(reply)//2,
                        trace=w.mark(reply.numpy()),input=w.mark(x.numpy())))
    return results


def compare(net,seq,y,noise,condition,arm):
    n=len(seq)
    initial,_=net.advance(seq[:,:4],net.start(n))
    st=initial
    raw=st.bank.clone()
    fingerprint=w.mark(raw.numpy())
    facts=ask(net,st,seq[:,4:10])
    diff=torch.zeros(n,dtype=torch.bool)
    results=[]
    for j in range(noise.shape[1]+1):
        if j in CHECKS:
            opens=st.commits.flatten()-initial.commits.flatten()
            # STAY counts the two positive gains per event. DIODE tests a
            # single permission, so count a proposed write once per event.
            r=row(net,seq,y,st,raw,fingerprint,facts,j,diff,opens)
            r["eligible"]=n*j
            after,_=net.advance(seq[:,10:11],st)
            results.append(dict(**r,mode=arm,panel=condition,
                 allow_changes=int((after.commits-st.commits).sum()),first_contacts=int(initial.commits.sum())))
        if j==noise.shape[1]:
            break
        st,_=net.advance(noise[:,j:j+1],st)
        diff|=(st.bank.view(torch.int32)!=raw.view(torch.int32)).flatten(1).any(1)
    return results


def get(root,form,seed,arm,wait):
    net,origin=base(root,form,seed)
    if arm=="raw":
        return net,origin,origin
    d=root/("v2diodeschool"+form.lower()+str(seed))
    end=time.monotonic()+wait
    while not (d/(arm+".json")).exists():
        if time.monotonic()>=end:
            raise RuntimeError("missing completed student")
        time.sleep(5)
    sha=digest(d/(arm+".pt"))
    assert sha==json.loads((d/(arm+".json")).read_bytes())["sha"]
    cp=torch.load(d/(arm+".pt"),map_location="cpu",weights_only=True)
    assert cp["config"]["origin"]==origin and cp["step"]==1200 and cp["mode"]==arm
    return mounted(net,cp["gate"],form),origin,sha


@torch.inference_mode()
def run(root,decks,history,form,seed,arm,wait):
    setup(seed)
    net,origin,weights=get(root,form,seed,arm,wait)
    folder=root/("v2diode"+arm+form.lower()+str(seed))
    folder.mkdir()
    start=time.monotonic()
    old=core(net,history)
    if arm=="raw":
        reference=json.loads((root/("v2routetied"+form.lower()+str(seed)*2)/"results.json").read_bytes())
        assert all(t["complete"]==r["complete"] and t["task"]==r["kind"] for t,r in zip(old,reference["records"]))
    outputs=[]
    with (folder/"attempts.jsonl").open("x") as out:
        for key,inputs in decks.items():
            resp=compare(net,*inputs,key,arm)
            for record in resp:
                out.write(json.dumps(record,allow_nan=False)+"\n")
            out.flush()
            outputs.extend(resp)
            print(form,seed,arm,key,*[resp[-1][k] for k in ("all_six","after","exact_all","positive")],
                  round(time.monotonic()-start,2),flush=True)
    data=dict(form=form,seed=seed,mode=arm,case_seed=SEED,origin=origin,weights=weights,
              program=digest(Path(__file__)),recheck=digest(Path(__file__).with_name("stay_run.py")),
              masks={k:[w.mark(x.numpy()) for x in t] for k,t in decks.items()},
              baseline=old,branches=outputs,elapsed=time.monotonic()-start)
    with (folder/"score.new").open("x") as fp:
        json.dump(data,fp,allow_nan=False)
    (folder/"score.new").rename(folder/"score.json")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--wait",type=int,default=0)
    p.add_argument("--forms",nargs="+",choices=("PD4","GP4"),default=("PD4","GP4"))
    p.add_argument("--seeds",type=int,nargs="+",choices=(1,2,3),default=(1,2,3))
    p.add_argument("--modes",nargs="+",choices=(*TYPES,"raw"),default=("raw",*TYPES))
    args=p.parse_args()
    setup(1)
    inputs={k:panel(i) for i,k in enumerate(("old","new"))}
    assert torch.equal(inputs["old"][0][:,:10],inputs["new"][0][:,:10])
    assert torch.equal(inputs["old"][1],inputs["new"][1])
    history=language()
    for j in args.seeds:
        for form in args.forms:
            for m in args.modes:
                run(args.root,inputs,history,form,j,m,args.wait)
