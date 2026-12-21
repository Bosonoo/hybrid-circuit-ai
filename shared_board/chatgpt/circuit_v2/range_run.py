"""RANGE B. Identity-bound alternatives are examiner-only. They never select a response."""
from pathlib import Path
import argparse
import sys
import time

import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from earmark_run import (prepare,actors,folder as parent,config as initial,VARIANTS,MODELS,
             digest,sig,read,save,proof,policy,deck,LOCK,TRIALS,bits,replay,roll,
             THRESHOLD,TEMPERATURE,scene,visible,line)
from earmark_cases import OBJECTS,NEXT
from notepad_course import codes


def folder(h,a,i):
    return parent(h,a,i)/"range"


def config(h,a,i):
    p=parent(h,a,i)/"answers"
    assert read(p/"settings.json")==initial(h,a,i)
    assert read(p/"result.json")["stamp"]==sig(read(p/"settings.json"))
    return dict(arm=a,seed=i,source=digest(p/"result.json"),course=LOCK,
          threshold=THRESHOLD,temperature=TEMPERATURE,engine=str(torch.__version__),
          programs={k:digest(Path(__file__).with_name(k+".py")) for k in (
          "range_run","earmark_cases","earmark_cell","earmark_fit","earmark_run","ownvoice_run",
          "notepad_desk","notepad_course","daybook_cell","surpriser_cell")})


def ids(actor,text):
    return list(actor.port.encode(codes(text)))


def error(observed,want,prefix):
    j=next((i for i,(s,t) in enumerate(zip(observed,want)) if s!=t),min(len(want),len(observed)))
    if observed==want:
        return -1,"exact"
    if j>=len(want) or j>=len(observed):
        return j,"length"
    if j<prefix:
        return j,"name"
    if j==prefix:
        return j,"transition"
    if want[j]==3:
        return j,"stop"
    return j,"action"


def trace(actor,h,label,observed=None):
    # Guided replay from a copy. Compare the probability at the model's
    # native temperature and the actual sampling temperature. Real answers
    # and menus have already been recorded on the autonomous branch.
    last=2
    cursor=replay(h)
    events=[]
    for j,next_id in enumerate(label):
        z,cursor=actor.net(torch.tensor([[last]]),cursor)
        raw=z[0,-1].double().masked_fill(~actor.port.mask,-torch.inf)
        p=raw.log_softmax(-1)
        t=(raw/TEMPERATURE).log_softmax(-1)
        ref=p[next_id]
        assert torch.isfinite(ref)
        k=int((p>ref).sum())+1
        alt=t.clone()
        alt[next_id]=-torch.inf
        top=int(p.argmax())
        other=int(alt.argmax())
        event=dict(j=j,effort=int(next_id==3),rank=k,ties=int((ref==p).sum()),
            p=float(ref.exp()),sample=float(t[next_id].exp()),lp=float(ref),lq=float(t[next_id]),
            stop=float(t[3].exp()),winner=float(t[top].exp()),rival=float(t[other].exp()),
            stop_won=int(top==3),winner_right=int(top==next_id),
            sampled_stop=int(observed is not None and j<len(observed) and observed[j]==3))
        events.append(event)
        last=next_id
    assert 1<=len(events)<=12
    return events


def guided(actor,after,r,goal,sampled):
    name=ids(actor,r["hero"])
    assert len(name)==3
    detail=[]
    raw=[]
    cool=[]
    first=-1
    kind=""
    for k in range(4):
        want=ids(actor,line(r,k))+[3]
        assert want[:3]==name
        log=trace(actor,after,want,sampled if goal==k else None)
        raw.append(sum(q["lp"] for q in log))
        cool.append(sum(q["lq"] for q in log))
        if k==goal:
            first,kind=error(sampled,want,len(name))
            detail=log
    assert kind and detail
    best=max(raw[j] for j in range(4) if j!=goal)
    margin=raw[goal]-best
    return dict(native=raw,cooled=cool,rank=1+sum(z>raw[goal] for z in raw),
            margin=margin,preferred=int(margin>1.e-8),err=first,stage=kind,
            guided=detail,all_top=int(all(x["winner_right"] for x in detail)),
            premature=int(first>=0 and first<len(sampled) and sampled[first]==3),
            sampling_only=int(first>=0 and all(x["winner_right"] and x["ties"]==1 for x in detail)))


def readout(actor,scores,after,r,rng,goal):
    # No goal or prompt string enters roll.
    future,out,gen=roll(actor,replay(after),rng.clone())
    text=out["text"]
    name=r["hero"]
    fits=[int(text==line(r,j)) for j in range(4)]
    item=fits.index(1) if any(fits) else -1
    valid=bool(goal>=0 and out["stopped"] and item==goal)
    row=dict(state=bits(after),first=out["first"],route=policy(scores),menu=scores.tolist(),
          text=sig(text),ended=int(out["stopped"]),length=len(out["ids"]),exact=int(valid),
          random=proof(gen),future=bits(future))
    info=dict(name=int(text.startswith(name+" ")),item=item,
              other=int(item>=0 and item!=goal),eligible=int(goal>=0))
    return row,info,out["ids"]


def probe(nets,atlas,r,j,opening,matched):
    state,rng,text,start=opening
    assert start==matched["first"]
    goal=start["item"] if start["accepted"] else -1
    ordinary=nets["parent"]
    def view(msg,is_page=False):
        return visible(ordinary.desk,atlas,scene(r,"check"),msg,is_page)
    def collect(actor,message):
        scores,after=actor.net.scan(message,state,False)
        # Match the precise preparatory record, even on an invalid opening.
        row,fields,used=readout(actor,scores,after,r,rng,start["item"])
        return dict(answer=row,info=fields),after,used
    compare={}
    first=view(r["check"])
    alternative=view(NEXT[0][(j+1)%len(NEXT[0])])
    for k in VARIANTS:
        actor=nets[k]
        normal,after,sequence=collect(actor,first)
        assert normal["answer"]==matched["models"][k]["direct"]
        same,_,_=collect(actor,alternative)
        compare[k]=dict(direct=normal,familiar=same)
        if goal>=0:
            normal["trace"]=guided(actor,after,r,goal,sequence)
        if k=="linked" and goal>=0:
            peer=(goal+1)%len(OBJECTS)
            for label,x,t in (("page",text,goal),("changed",r["hero"]+" found the "+OBJECTS[peer]+".",peer)):
                levels,branch=actor.net.scan(view(x,True),after,True)
                proposed,parts,_=readout(actor,levels,branch,r,rng,t)
                compare[k][label]=dict(answer=proposed,info=parts)
    assert bits(state)==start["state"] and proof(rng)==start["random"]
    return dict(accepted=start["accepted"],item=goal,comparisons=compare)


@torch.no_grad()
def run(h,a,i):
    p=parent(h,a,i)/"answers"
    plan=config(h,a,i)
    dest=folder(h,a,i)
    dest.mkdir(exist_ok=True)
    save(dest/"settings.json",plan)
    known=read(p/"result.json")
    nets,atlas,_=actors(h,a,i)
    _,tests,key=deck(h)
    assert sig(key)==LOCK and len(tests)==TRIALS
    stamps=[]
    for j,r in enumerate(tests):
        orig=p/("case%02d.json"%j)
        out=dest/orig.name
        assert digest(orig)==known["reports"][j]
        material=read(orig)
        if not out.exists():
            start=time.monotonic()
            openings,meta=prepare(nets,atlas,r,i,j)
            assert meta==material["opening"]
            rows=[probe(nets,atlas,r,j,s,previous) for s,previous in zip(openings,material["samples"],strict=True)]
            save(out,dict(j=j,source=digest(orig),setup=sig(plan),rows=rows,seconds=time.monotonic()-start))
        doc=read(out)
        assert doc["source"]==digest(orig) and doc["setup"]==sig(plan)
        stamps.append(digest(out))
        if j%2==1:
            print(a,i,j+1,flush=True)
    save(dest/"result.json",dict(sources=stamps,setup=sig(plan)))


if __name__=="__main__":
    x=argparse.ArgumentParser()
    x.add_argument("h",type=Path)
    x.add_argument("a",choices=MODELS)
    x.add_argument("i",type=int,choices=(1,2,3))
    run(**vars(x.parse_args()))
