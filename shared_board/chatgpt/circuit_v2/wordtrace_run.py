"""WORDTRACE. Measure intact word charges and unaided decisions after a distraction."""
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple
import argparse
import re
import sys
import time

import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from wholeword_run import (listen,generate,create,group_by_turns,code,MODELS,VARIANTS,
     definitions,read,digest,proof,signature,save,batches,CAP,SEAL,store)
from wholeword_cell import SITES,ROWS,VALUE,STEPS,CHANNELS,Stream
from wholeword_cases import ROLES

EPS=2.e-5
TIE=1.e-6
VIEWS=("ordinary","early","query","joint","gate","before")
FRESH=tuple("fresh_"+k+"_delay" for k in ROLES)
PANELS=FRESH+tuple("extra_"+k for k in ROLES)+("change",)


def path(root,arm,seed):
    return root/("v2wordtrace"+arm+str(seed))


def label(arm,seed,folder):
    last=read(folder/"restart.json")
    final=read(folder/"result.json")
    assert last["result"]==digest(folder/"result.json") and last["drift"]==0
    assert final["outputs"]==digest(folder/"answers.private")
    return dict(arm=arm,seed=seed,setup=SEAL,earlier=digest(folder/"restart.json"),
        reference=final["outputs"],limit=CAP,views=list(VIEWS),tolerance=EPS,tie=TIE,
        code={k:digest(Path(__file__).with_name(k+".py")) for k in
        ("wordtrace_run","wholeword_cell","wholeword_course","wholeword_cases","wholeword_run")})


class Turn(NamedTuple):
    keep:torch.Tensor
    write:torch.Tensor
    value:torch.Tensor
    query:torch.Tensor


class Tap:
    """Intercept only actual linear layer outputs on the ordinary forward call."""
    def __init__(self,network):
        self.net=network
        self.initial=network.initial
        self.alphabet=network.alphabet
        self.traces=[]

    def receive(self,x,old,view):
        assert view=="live"
        data={}
        def record(key):
            def hook(layer,args,out):
                assert key not in data
                data[key]=out
            return hook
        handles=[getattr(self.net,k).register_forward_hook(record(k)) for k in ("write","permit")]
        try:
            result=self.net.receive(x,old,view)
        finally:
            for h in handles:
                h.remove()
        logits=data["write"]-3.
        gate=data["permit"].unsqueeze(-2)
        if self.net.variant=="local":
            logits=logits+gate
        logits=logits.masked_fill(~x.mask[...,None],-torch.inf)
        portion=F.pad(logits,(0,0,1,0)).softmax(2)[:,0,1:]
        if self.net.variant=="protect":
            portion=portion*gate[:,0].sigmoid()
        width=portion.shape[1]
        assert 0<width<=SITES
        hold=(1.-portion.sum(1)).clamp(0.,1.)
        assert torch.equal(hold,result.keep)
        raw=old.new_zeros((len(old),SITES,VALUE))
        raw[x.sample,x.place]=x.features[:,-VALUE:]
        self.traces.append(Turn(hold,F.pad(portion,(0,0,0,SITES-width)),raw,result.address))
        return result

    def finish(self,indices):
        assert sum(len(x.keep) for x in self.traces)==len(indices)
        return Turn(*(torch.cat(x,0)[indices] for x in zip(*self.traces,strict=True)))


def hear(body,port,networks,lines,old,last):
    blocks=defaultdict(list)
    taps={k:Tap(m) for k,m in networks.items()}
    for j,s in enumerate(lines):
        blocks[0 if not old else len(port.encode(s))].append(j)
    invert=torch.argsort(torch.tensor([j for p in blocks.values() for j in p]))
    head,new=listen(body,port,taps,lines,old,last)
    return head,{k:new[k,"live"] for k in taps},{k:t.finish(invert) for k,t in taps.items()}


def attributed(steps,states):
    """Fixed forward trace, never a learned routing aid. Check all 6,144 entries."""
    assert len(steps)==len(states)>0
    retained=[]
    mats=[]
    at=[]
    errors=[]
    for t,s in zip(steps,states,strict=True):
        retained=[m*t.keep[:,None] for m in retained]+[t.write]
        mats.append(t.value)
        total=torch.cat(retained,dim=1)
        assert total.min()>=0 and total.sum(1).max()<=1.+EPS
        values=torch.cat(mats,dim=1)
        bank=total.transpose(1,2).double()@values.double()
        beta=(total.double()@t.query.double().unsqueeze(-1)).squeeze(-1)
        current=(beta.unsqueeze(1)@values.double())[:,0]
        error=max(float((bank-s.bank).abs().max()),float((current-s.active.flatten(1)).abs().max()))
        assert error<=EPS
        errors.append(error)
        at.append(total)
    return tuple(at),beta,max(errors)


def inspect_case(case,j,charges,beta,first_error):
    # The examiner has the printed lines and expected answer. Its labels
    # cannot enter the replay, which has already produced its reply.
    words=[re.findall("[A-Za-z]+",x) for x in case["turns"]]
    labels=[(u,k,v) for u,line in enumerate(words) for k,v in enumerate(line)]
    idx=torch.tensor([u*SITES+k for u,k,_ in labels])
    want=torch.tensor([v==case["target"] for _,_,v in labels])
    assert want.sum()==1
    source,slot,_=labels[int(want.long().argmax())]
    location=source*SITES+slot
    viewed=beta[j,idx]
    strength=viewed[want].sum().item()
    other=viewed.clone()
    other[want]=0.
    winner=int(viewed.argmax())
    rival=float(other.max())
    active=charges[-1][j,location]
    deposit=charges[source][j,location]
    through=charges[-2][j,location]
    rows=float(active.max())
    assert rows<=float(through.max())+EPS<=float(deposit.max())+2*EPS
    mass=float(viewed.sum())
    assert mass<=1.+EPS
    background=float(beta[j].sum())
    assert abs(background-mass)<EPS
    return dict(sites=len(labels),turns=len(words),source=source,slot=slot,
        deposit=float(deposit.max()),before=float(through.max()),surviving=rows,
        initial_sum=float(deposit.sum()),surviving_sum=float(active.sum()),
        strongest=int(active.argmax()),available=int(rows>.5+TIE),border=int(abs(rows-.5)<=TIE),
        installed=int(float(deposit.max())>.5+TIE),remained=int(float(through.max())>.5+TIE),
        read=strength,rival=rival,tie=int(abs(strength-rival)<=TIE),unused=max(0.,1.-mass),
        dominates=int(strength>rival+TIE),clear=int(strength>.5+TIE),
        chosen_turn=labels[winner][0],chosen_slot=labels[winner][1],error=first_error)


def answer(reader,raw,case):
    text=reader.decode(raw["ids"][:-1] if raw["ids"][-1]==3 else raw["ids"])
    finished=raw["ids"][-1]==3
    success=finished and text==case["target"]
    index=-1
    place=-1
    if finished:
        for k,line in enumerate(case["turns"]):
            values=re.findall("[A-Za-z]+",line)
            if text in values:
                index,place=k,values.index(text)
                break
    return dict(right=int(success),ended=int(finished),length=len(raw["ids"]),
                turn=index,position=place,confidence=raw["prob"][0],output=signature(raw))
def replace(s,bank,query):
    current=(query[:,None,:]@bank).reshape(-1,STEPS,CHANNELS)
    return s._replace(bank=bank,active=current)


def controls(states,trace,clean,early):
    s=states[-1]
    return dict(ordinary=s,early=replace(s,states[0].bank,trace[-1].query),
            query=replace(s,s.bank,early.query),joint=replace(s,states[0].bank,early.query),
            gate=s._replace(opening=clean.opening),
            before=replace(s,states[-2].bank,trace[-1].query))


def match(original,r,s):
    assert len(original)==len(r)
    for j,(a,b) in enumerate(zip(original,r,strict=True)):
        assert dict(**b,opening=float(s.opening[j].sigmoid()))==a


def chunk(reader,port,networks,records,source,comparison,reference):
    memory=[]
    fields=[]
    old={}
    parts=list(zip(*(x["turns"] for x in records),strict=True))
    for k,turn in enumerate(parts):
        head,old,trace=hear(reader.net,port,networks,batches(turn),old,k==len(parts)-1)
        memory.append(old)
        fields.append(trace)
    fresh=bool(comparison)
    if fresh:
        assert len(parts)==3
        assert all(c["turns"]==[a["turns"][0],a["turns"][2]] and c["target"]==a["target"]
                     for c,a in zip(comparison,records,strict=True))
        first,before,immediate=hear(reader.net,port,networks,batches(parts[-1]),memory[0],True)
    output={}
    for name,region in networks.items():
        states=[z[name] for z in memory]
        taps=[z[name] for z in fields]
        stamp=code(states[-1])
        if fresh:
            r,_,_=generate(reader.net,port.mask,region,first,before[name],CAP)
            match([x[name] for x in reference],r,before[name])
            alternatives=controls(states,taps,before[name],immediate[name])
            assert tuple(alternatives)==VIEWS
        else:
            alternatives=dict(ordinary=states[-1])
        trials=[]
        for key,state in alternatives.items():
            raw,_,_=generate(reader.net,port.mask,region,head,state,CAP)
            if key=="ordinary":
                match([x[name] for x in source],raw,state)
            trials.append([answer(reader,z,r) for z,r in zip(raw,records,strict=True)])
        assert code(states[-1])==stamp
        charges,beta,err=attributed(taps,states)
        output[name]=[dict(details=inspect_case(r,j,charges,beta,err),policy=float(states[-1].opening[j].sigmoid()),
                arms={key:trials[q][j] for q,key in enumerate(alternatives)})
                for j,r in enumerate(records)]
    return output


def run(root,arm,seed):
    folder=path(root,arm,seed)
    folder.mkdir(exist_ok=True)
    loc,reader,port,networks,conf,jobs=create(root,arm,seed)
    stamp=label(arm,seed,loc)
    save(folder/"settings.json",stamp)
    expected=read(loc/"answers.private")
    tests,_,_=definitions(root)
    complete={}
    for k in PANELS:
        dest=folder/(k+".json")
        if not dest.exists():
            start=time.monotonic()
            rows=tests[k]
            values={v:[None]*len(rows) for v in VARIANTS}
            for ix in group_by_turns([r["turns"] for r in rows]):
                take=lambda group,ix=ix:[group[j] for j in ix]
                new=k.replace("_delay","_now")
                fresh=k in FRESH
                results=chunk(reader,port,networks,take(rows),take(expected[k]),
                       take(tests[new]) if fresh else [],take(expected[new]) if fresh else [])
                for n,mode in results.items():
                    for i,z in zip(ix,mode,strict=True):
                        assert values[n][i] is None
                        values[n][i]=z
            assert all(all(r) for r in values.values())
            seconds=time.monotonic()-start
            store(dest,dict(panel=k,setup=signature(stamp),rows=values,seconds=seconds))
            print(arm,seed,k,len(rows),round(seconds,1),flush=True)
        assert read(dest)["setup"]==signature(stamp)
        complete[k]=digest(dest)
    save(folder/"result.json",dict(config=signature(stamp),panels=complete))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=MODELS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    a=cli.parse_args()
    with torch.inference_mode():
        run(a.root,a.arm,a.seed)
