"""Measure Shift release in an unbroken simulated response without altering the events."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import string
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import atlas_test as atlas
import canvas_scene as desk
import checkpoint as ck
import contract as io
from fit_mature import parent_check
import paper_window as w
import postmark_test as first
from read_reply import analyse
from runtime import copy
from trainer import now


BATCH=52
ORIGIN=24100837
START=24120847
STEPS=160


def lessons():
    rng=random.Random(ORIGIN)
    omitted=atlas.reserved()|{x[k] for x in atlas.names() for k in ("before","after")}
    examples=[]
    roles=atlas.w.ROLES
    for u in string.ascii_uppercase:
        for v in string.ascii_lowercase:
            name=u+v+"".join(rng.choices(string.ascii_lowercase,k=4))
            while name in omitted:
                name=u+v+"".join(rng.choices(string.ascii_lowercase,k=4))
            j=len(examples)
            role=roles[j%6]
            form=(j//6)%2
            q,r=atlas.q.tell([name],role,form)[0]
            assert max(len(q)+7,len(r))<48
            examples.append(dict(subject=role,name=name,text="Q: "+q+"\nA: ",target=r,form=form))
    assert len(examples)==13*BATCH==len({e["name"] for e in examples})
    return examples


class Observe:
    """A measurement tap downstream of the transition, unavailable to tick."""
    def __init__(self,net):
        self.initial=net.initial
        self.model=net

    def tick(self,obs,st):
        out,v,p=self.model.tick(obs,st)
        # Do not index this trace with a label inside the network.
        self.levels=torch.stack((obs.keys[:,io.K],obs.keys[:,:io.K].amax(1),
            out.modifiers[:,0],out.keys[:,1:].amax(1),out.keys[:,0]),-1)
        return out,v,p


class Loop(w.Loop):
    def trace(self,screen):
        copy(self.screen,screen)
        copy(self.state,w.initial(self.net,screen))
        audit=screen.frame.new_empty(STEPS,len(screen.font),len(w.FIELDS)+5)
        for j in range(STEPS):
            if self.graph is not None:
                self.graph.replay()
                row=self.tape
            else:
                row=self.step()
            audit[j,:,:-5].copy_(row)
            audit[j,:,-5:].copy_(self.net.levels)
        z=audit.transpose(0,1).cpu()
        return z[:,:,:-5],z[:,:,-5:]


def evidence(item,events,level):
    main,shift,sent=(events[:,w.FIELDS.index(k)] for k in ("main","shift","delivered"))
    assert torch.equal(shift[:-1],level[1:,0]) and torch.equal(main[:-1],level[1:,1])
    assert int(sent.sum())==len(item["output"])
    before=item["predicted"]
    after=item["output"]
    mismatch=next((i for i,(a,b) in enumerate(zip(before,after)) if a!=b),
                  min(len(before),len(after)) if len(before)!=len(after) else None)
    z=torch.cat((level,main[:,None],shift[:,None],sent[:,None]),1)
    tape=[[j,*z[j].tolist()] for j in range(len(z)) if any(z[j,k]>.5 for k in (0,1,5,6,7))]
    if mismatch is None:
        return dict(match=True,place=-1,cased=False,issued=tape)
    return dict(match=False,place=mismatch,cased=before.lower()==after.lower(),issued=tape)


def check(net,seed,device):
    origin,salt,cases,_=atlas.setup(8)
    supplied=f"v2atlasgreet{seed}p08cut"
    past=json.loads((ck.private(supplied)/f"cut_{origin}.json").read_bytes())
    display=desk.Desktop(origin,8,device)
    assert display.address==past["placement"]
    pad=desk.Pad(display)
    lines,expected=first.prompt(cases,0)
    screen=pad.image(lines,salt)
    assert first.digest(screen.frame)==past["letters"][0]
    audit,levels=Loop(Observe(net),pad,screen).trace(screen)
    results=analyse(pad,audit,lines,expected)
    return dict(original=supplied,unchanged=results==past["early"][0],
               rows=[dict(**r,**evidence(r,x,t)) for r,x,t in zip(results,audit,levels,strict=True)])


def test(net,pad,examples,device):
    loop=None
    hashes=[]
    results=[]
    for j in range(13):
        group=examples[BATCH*j:BATCH*(j+1)]
        lines=[r["text"] for r in group]
        desired=[r["target"] for r in group]
        screen=pad.image(lines,START+997*j)
        hashes.append(first.digest(screen.frame))
        if loop is None:
            loop=Loop(Observe(net),pad,screen)
        events,levels=loop.trace(screen)
        rows=analyse(pad,events,lines,desired)
        for k,(t,r,e,f) in enumerate(zip(group,rows,events,levels,strict=True)):
            results.append(dict(trial=j*BATCH+k,name=t["name"],subject=t["subject"],prompt=t["text"],
                         **r,**evidence(r,e,f)))
        print(j,sum(r["complete"] for r in rows),sum(not r["match"] for r in results),flush=True)
    return results,hashes


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    net,d=assembly.load(a.checkpoint,a.device)
    seed=net.core.seed
    stage=d["config"]["stage"].removeprefix("rehearse_")
    source=parent_check(a.checkpoint,stage+".json")
    assert seed==source["seed"] and source["verified"] and stage in ("greet","relax")
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    meta=dict(seed=seed,checkpoint=a.checkpoint,sha256=source["sha256"],stage=stage,device=a.device,
              origin=ORIGIN,start=START,batch=BATCH,ticks=STEPS,os_input=False,updates=0,usd=0.)
    ck.record(folder/"settings.json",dict(**meta,at=now(),sources=ck.source()))
    before=time.perf_counter()
    previous=check(net,seed,a.device)
    ck.record(folder/"check.json",previous)
    print("reference",previous["unchanged"],previous["rows"][4]["output"],flush=True)
    if stage=="greet":
        assert previous["unchanged"]
    examples=lessons()
    records,proofs=test(net,w.Pad(a.device),examples,a.device)
    course=hashlib.sha256(json.dumps(examples,sort_keys=True).encode()).hexdigest()
    ck.record(folder/"visits.json",records)
    ck.record(folder/"turnkey.json",dict(**meta,matched=True,frames=proofs,deck=course,
              seconds=time.perf_counter()-before))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    run(p.parse_args())
