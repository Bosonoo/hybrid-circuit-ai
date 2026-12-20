"""Unforced one-turn notebook interventions on the final JOT fits."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
import sys

import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from jotlex_cases import FIELDS,exams,trace,signature,result,collapse,LIMIT
from jot_tune import FAMILIES,readpack
from jot_run import actor_for
from jot_trial import direct,decode
from galley_run import codes
from waymark_run import dump
from book_train import digest


def select(state,indices):
    return tuple(tuple(x[indices] for x in layer) for layer in state)


def step(net,state,out):
    scores,current=net(torch.tensor(out)[:,None],state)
    return scores[:,0],current


def probability(net,scores,state,sequences):
    # Teacher-forced scores over canonical encodings, including end of turn.
    # This is a separate counterfactual branch, never used to generate an answer.
    ys=[[*row,3] for row in sequences]
    width=max(map(len,ys))
    vals=torch.zeros(len(ys))
    for j in range(width):
        y=torch.tensor([s[j] if j<len(s) else -1 for s in ys])
        vals+=torch.where(y>=0,scores.float().log_softmax(-1).gather(1,y.clamp_min(0)[:,None])[:,0],0.)
        if j+1<width:
            scores,state=step(net,state,y.clamp_min(0).tolist())
    return vals.tolist()


def reply(actor,scores,state):
    words=[""]*len(scores)
    done=[""]*len(words)
    for _ in range(LIMIT):
        y=scores.argmax(-1).tolist()
        for j,i in enumerate(y):
            if done[j]:
                continue
            ink=actor.port.output[i]
            if i==3:
                done[j]="sent" if words[j] else "empty"
            elif i<8 or ink is None:
                done[j]="invalid"
            else:
                words[j]+=decode(ink)
        if all(done):
            break
        scores,state=step(actor.net,state,[v if not done[j] else 3 for j,v in enumerate(y)])
    return list(zip(words,[reason or "limit" for reason in done],strict=True))


@torch.inference_mode()
def judge(actor,reader,rows):
    def enc(text):
        ids=actor.port.encode(codes(text))
        assert ids==reader.tokens(text)
        return ids
    # Only the question is present before choosing 4 (open).
    q=[[0,1,*enc(r["q"]),3,2] for r in rows]
    scores,state=reader.advance(q)
    records=[dict(open=t,back=-1,reply="",stop="none",loga=0.,logb=0.)
             for t in scores.argmax(-1).tolist()]
    active=[j for j,x in enumerate(records) if x["open"]==4]
    if active:
        pages=[[4,7,*enc(rows[j]["page"]),7] for j in active]
        scores,state=reader.advance(pages,select(state,active))
        for j,t in zip(active,scores.argmax(-1).tolist(),strict=True):
            records[j]["back"]=t
        which=[idx for idx,j in enumerate(active) if records[j]["back"]==5]
        got=[active[j] for j in which]
        if got:
            scores,state=step(actor.net,select(state,which),[5]*len(got))
            free=reply(actor,scores,state)
            exact=probability(actor.net,scores,state,[enc(rows[j]["answer"]) for j in got])
            rival=probability(actor.net,scores,state,[enc(rows[j]["foil"]) for j in got])
            for j,(v,stop),a,b in zip(got,free,exact,rival,strict=True):
                records[j].update(reply=v,stop=stop,loga=a,logb=b)
    return records


def individual(actor,r,d):
    # Confirm selected single trajectories against the multi-turn implementation.
    _,note,route,edits,txt,sent=direct(actor,None,r["q"],r["page"],r["hidden"])
    if d["stop"]=="sent":
        assert (route,edits,sent,txt)==(["open","back","send"],[],True,d["reply"])
    if d["open"]!=4:
        assert not route or route[0]!="open"
    if d["open"]==4 and d["back"]!=5:
        assert route[:2]!=["open","back"]


@torch.inference_mode()
def run(root,arm,seed):
    actor,reader=actor_for(root,arm,seed,True)
    tag=arm+str(seed)
    out=root/("v2jotlex"+tag)
    data,info=readpack(root,seed)
    rows=list(exams())
    exposures=trace(data.numpy(),reader.tokens)
    records=[]
    for start in range(0,len(rows),40):
        batch=rows[start:start+40]
        answers=judge(actor,reader,batch)
        records+=answers
        if start%160==0:
            k=(start//160*7)%len(batch)
            individual(actor,batch[k],answers[k])
    report=[result(r,exposures,reader.tokens,d) for r,d in zip(rows,records,strict=True)]
    main,cells=collapse(report)
    # Repeated, identical stimuli should cause identical free behaviour.
    which={}
    for r,d in zip(rows,records,strict=True):
        stimulus=(r["q"],r["page"])
        observed=(d["reply"],d["stop"],d["open"],d["back"])
        assert which.setdefault(stimulus,observed)==observed
    script={k:digest(Path(__file__).with_name(k+".py")) for k in
            ("jotlex_cases","jotlex_run","jot_tune","jot_run","jot_trial","book_reply","galley_run")}
    cfg=dict(run=tag,seed=seed,parameter=actor.proof["speech"],stream=info["sha256"],
             alphabet=info["alphabet"],script=script,limit=LIMIT,subjects=len(which),cases=signature(rows))
    blob=json.dumps(records,separators=(",",":"),allow_nan=False).encode()
    out.mkdir(exist_ok=True)
    doc=dict(settings=cfg,sha256=sha256(blob).hexdigest(),trace=signature(exposures),
             main=main,cells=cells,rows=report)
    dump(out/"replies.private",blob)
    dump(out/"result.json",json.dumps(doc,sort_keys=True,allow_nan=False).encode())
    print(tag,"distinct",len(which),main,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("arm",choices=FAMILIES)
    p.add_argument("seed",type=int,choices=(1,2,3))
    ns=p.parse_args()
    run(ns.root,ns.arm,ns.seed)
