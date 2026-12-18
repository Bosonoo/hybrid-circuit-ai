"""Render a new meaning under two opposite histories. No backpropagation."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import argparse
import json
import time

import numpy as np
import torch

import assembly
import checkpoint as ck
from alias_memory import archive,with_archive
from alias_run import proof
from alias_visits import OwnerPad
from analog import different
from caution_test import Monitor
from colour_life import optical
import contract as io
import lagoon_world as lab
from mature import Live,RecentSpeed
import paper_window as w
from pending import Pause
from recital import Talk
from sustain import Return
from trainer import now
import twin
from two_paint import Arm
from visit_full import read,write,fp
from weave import replay
from word_world import FRAMES


class Inspector:
    """Privileged read-only probe. It is never handed to the learner."""
    def __init__(self,net,pad,doc,device):
        n=len(doc["names"][0])
        self.field=net.field
        words=[word for level in doc["names"] for word in level]
        z=twin.contacts(replay(net,pad,words))
        self.key=z.reshape(lab.COUNT,n,-1).transpose(0,1)
        self.end=torch.as_tensor(doc["colours"],device=device).float().transpose(0,1)/255.
        self.old=torch.as_tensor(doc["old"],device=device).float()/255.
        self.collisions=int((twin.rate(self.key[:,None],self.key[:,:,None])>=.95).sum()-n*lab.COUNT)

    def examine(self,personal,t):
        count=min(lab.COUNT,max(1,t+1 if t<2 else t))
        y=self.end[:,:count].clone()
        if t<2:
            y[:,0]=self.old
        z=self.key[:,:count]
        hit,observed,_,_=self.field.many(personal,z)
        found=hit[:,:,0]
        yes=found&((observed-y).norm(dim=-1)<=.10)
        wrong=found&~yes
        old=found[:,0]&((observed[:,0]-self.old).norm(dim=-1)<=.10)
        pair=yes[:,:2].all(1)
        return dict(step=t,remaining=max(0,min(t,34)-2),n=len(yes),count=count,
              total=yes.numel(),right=int(yes.sum()),first=int(yes[:,0].sum()),
              old=int(old.sum()) if t>=2 else None,wrong=int(wrong.sum()),
              missing=int((~found).sum()),both=int(pair.sum()),
              second=int(yes[:,1].sum()) if count>=2 else None),pair.tolist()


def annotated(net,device,folder,origin,setup,session):
    doc=lab.course(origin)
    n=len(doc["old"])
    pad=session.pad
    inspect=Inspector(net,pad,doc,device)
    current=None
    outcomes=[]
    first=[None]*n
    safe=[True]*n
    evidence=[]
    final=None
    for t,group,salt,questions,spectra in lab.lessons(origin,doc):
        owner=group!="foreign"
        page=lab.card(pad,questions,spectra,salt,not owner)
        before=w.initial(net,page,current)
        if current is not None:
            assert before.live is current.live and before.body is current.body
        if session.reader is None:
            session.reader=Monitor(net,pad,page)
        current,tape=session.reader.run(page,before,FRAMES)
        observed=optical(pad,tape[:,:,:-4],questions)
        changed,usage=different(net.field,archive(before.live),archive(current.live))
        writes,links,_,_=tape[:,:,-4:].int().sum(1).T
        events=sum(bool(x["event"]) for x in observed)
        # A foreign message should never enter the scanner. The owner
        # messages each require complete optical evidence and one write.
        read_ok=[x["read"] if owner else not (x["heard"] or x["end"]) for x in observed]
        wrong=(writes>int(owner))|(changed&(not owner))
        missed=owner&((writes==0)|~changed)
        for j,r in enumerate(observed):
            risk=bool(r["event"] or wrong[j] or links[j])
            fault=("read" if not read_ok[j] else "device" if r["event"] else
                   "link" if links[j] else "extra_write" if wrong[j] else
                   "no_write" if missed[j] else None)
            if fault and first[j] is None:
                first[j]=dict(step=t,reason=fault,shown=questions[j],heard=r["heard"])
            safe[j]&=not risk
        ev=dict(step=t,group=group,screen=proof(page.frame),light=proof(page.sample),
                readings=sum(read_ok),eligible=n if owner else 0,presented=n,
                writes=int(writes.sum()),contents=int(changed.sum()),usage=int(usage.sum()),
                links=int(links.sum()),devices=events,wrong=int(wrong.sum()),missed=int(missed.sum()))
        outcomes.append(ev)
        ck.log(folder/"lessons.jsonl",dict(origin=origin,**ev))
        if t in lab.INSPECT:
            z,final=inspect.examine(archive(current.live),t)
            evidence.append(z)
            print(origin,t,z["first"],z["both"],z["right"],z["total"],"current writes",ev["writes"],flush=True)
    assert len(outcomes)==36 and final is not None and current is not None
    assert not current.body.buttons.any() and not current.body.keys.any()
    # This is a full restart. Do not add an external table of facts.
    bag=dict(checkpoint=setup["checkpoint"],digest=setup["digest"],seed=setup["seed"],
             stamp=setup["stamp"],origin=origin,ticks=FRAMES*36,state=current,rng=ck.rng(device))
    stored=write(folder,"lesson_"+str(origin),bag)
    meta=dict(snapshot=stored,sha256=fp(stored),memory=proof(archive(current.live)),all_up=True)
    complete=[f is None and ok and good for f,ok,good in zip(first,safe,final,strict=True)]
    summary={k:sum(x[k] for x in outcomes) for k in
             ("presented","eligible","readings","writes","contents","links","devices","wrong","missed")}
    summary.update(histories=n,retained=sum(final),safe=sum(safe),complete=sum(complete))
    return dict(origin=origin,**meta,course=outcomes,diagnostic=evidence,first=first,
               safe=safe,retained=final,complete=complete,summary=summary,collisions=inspect.collisions)


def recover(name,origin,meta,device,mode):
    prior=ck.private(name)
    old=json.loads((prior/"settings.json").read_bytes())
    record=json.loads((prior/f"study_{origin}.json").read_bytes())
    for k in ("seed","stage","stamp","digest","checkpoint","split","origins","device"):
        assert old[k]==meta[k],k
    pt=record["snapshot"]
    assert ck.locate(pt).parent==prior and fp(pt)==record["sha256"]
    with torch.serialization.safe_globals([Live,Return,Pause,Talk,Arm]):
        x=read(pt,device)
    for k in ("seed","stamp","digest","checkpoint"):
        assert x[k]==meta[k],k
    assert x["ticks"]==FRAMES*36 and x["origin"]==origin
    state=x["state"]
    assert not state.body.buttons.any() and not state.body.keys.any()
    old=archive(state.live)
    assert proof(old)==record["memory"]
    ck.restore(x["rng"],device)
    if mode=="swap":
        state=state._replace(live=with_archive(state.live,old.roll(len(old)//2,0)))
    if mode=="erased":
        state=state._replace(live=with_archive(state.live,torch.zeros_like(old)))
    return state,record


def setup(a,net,data):
    return dict(seed=net.core.seed,stage=data["config"]["stage"],checkpoint=a.checkpoint,
         stamp=data["stamp"],digest=fp(a.checkpoint),device=a.device,split=a.split,
         origins=list(lab.SPLITS[a.split]),pages=36,ticks=FRAMES,updates=0,os_input=False,usd=0.)


@torch.no_grad()
def run(a):
    from types import SimpleNamespace
    net,d=assembly.load(a.checkpoint,a.device)
    assert isinstance(net,RecentSpeed)
    meta=setup(a,net,d)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(**meta,sources=ck.source(),at=now()))
    session=SimpleNamespace(reader=None,pad=OwnerPad(a.device))
    for o in meta["origins"]:
        start=time.perf_counter()
        result=annotated(net,a.device,folder,o,meta,session)
        result["seconds"]=round(time.perf_counter()-start,4)
        json.dumps(result,allow_nan=False)
        ck.record(folder/f"study_{o}.json",result)
        print(o,result["summary"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--split",choices=tuple(lab.SPLITS),default="check")
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    run(p.parse_args())
