"""REBOUND. Fit a single post-view change without updating the rest of the writer."""
from pathlib import Path
import argparse
import sys
import time

import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import haven_run as old
from haven_run import (digest,read,save,MODELS,sig,opening,visible,scene,bits,decide)
from ownvoice_run import codes
from coda_cases import OBJECTS,ENDS
from rebound_cases import (decks,SEED,DEMO,PHOTOS,LESSONS,PHASES,chosen,order,assign,BATCH,
                           UPDATES,VERSIONS)
from rebound_cell import (context,Drive,Bounce,loss,STEPS,SIZE,WIDTH,RANGE,FIELD)
from remit_fit import (proof,signature,setup,atomic,resume,checksum,gradient,check_load)

LOCK="4b7d886875fcc4e69ad93afe203743dd9177bfc4e2486e6b82e092f00924f3ea"


def folder(h,a,i):
    return h/("v2reboundfit"+a+str(i))


def config(h,a,i,deck):
    assert sig(deck[-1])==LOCK
    prior=old.parent(h,a,i)
    control=old.fits(h,i)
    assert read(control/"restart.json")["result"]==digest(control/"result.json")
    return dict(arm=a,seed=i,seal=LOCK,parent=digest(prior/"result.json"),gate=digest(control/"result.json"),
                count=PHOTOS,versions=list(VERSIONS),steps=UPDATES,batch=BATCH,clip=1.,lr=.003,
                seed_offset=SEED,decay=.002,beta1=.9,beta2=.98,ceiling=RANGE,width=WIDTH,
                added=(FIELD+SIZE+1)*WIDTH+(WIDTH+1)*SIZE,extra_state=0,
                engine=str(torch.__version__),code={k:digest(Path(__file__).with_name(k+".py"))
                  for k in ("rebound_cases","rebound_cell","rebound_fit","haven_cell","haven_run",
                  "surpriser_cell","ownvoice_run","parchment_paths","remit_fit","inset_fit","book_train")})


def body(h,a,i,deck):
    return old.writers(h,a,i,old.config(i,deck[3][-1]))


def stack(rows):
    return Drive(*(torch.cat(z,0).contiguous() for z in zip(*rows,strict=True)))


@torch.no_grad()
def practice(writers,atlas,i,j,r):
    w=writers["ordinary"]
    actor=writers["learned"] if chosen(j) else w
    init,words,h,_,rng=opening(w,atlas,r,i,j,"lesson")
    assert words==r["given"] and init["accepted"] and init["item"]==r["choice"]
    def eye(x,part="check",view=False):
        return visible(w.desk,atlas,scene(r,part),x,view)
    query=eye(r["check"])
    paper=[(x,eye(r["hero"]+" found the "+OBJECTS[x]+".",view=True))
           for x in (r["choice"],(r["choice"]+1+j%3)%4)]
    samples=[]
    receipts=[]
    for case in PHASES:
        m=-1
        middle=h
        if case!="intact":
            lev,middle=actor.net.scan(eye(r[case],"edit"),h,False)
            m=decide(lev.tolist())
        # Possible reads are demonstrated in practice even when the parent
        # would prefer not to open. Give them no earned-action credit.
        menu,active=w.net.scan(query,middle,False)
        for lane,(item,light) in enumerate(paper):
            levels,observed=w.net.scan(light,active,True)
            cue,p,z=context(w.net.change,active,observed)
            label=(r["changed"]+ENDS[r["second"]] if case=="change" else r["hero"]+ENDS[item])
            ids=[*w.port.encode(codes(label)),3]
            assert len(ids)<=STEPS
            target=torch.tensor([ids+[0]*(STEPS-len(ids))])
            samples.append(Drive(z,p,*cue,target))
            receipts.append(dict(case=case,exchange=lane,middle=m,choice=decide(menu.tolist()),
                final=decide(levels.tolist()),entry=bits(active),after=bits(observed),
                reference=sig(label),pieces=len(ids)))
    assert bits(h)==init["live"]
    return stack(samples),dict(opening=sig(init),policy=chosen(j),receipts=receipts)


def collect(root,setup_id,writers,atlas,i,drills,restart):
    parts=[]
    hashes=[]
    for j,r in enumerate(drills):
        path=root/("course%02d.json"%j)
        data=path.with_suffix(".pt")
        if not path.exists() and not restart:
            t=time.monotonic()
            sample,trace=practice(writers,atlas,i,j,r)
            atomic(data,lambda q:torch.save(tuple(sample),q))
            save(path,dict(setup=setup_id,j=j,case=sig(r),file=digest(data),seconds=time.monotonic()-t,
                           **trace))
        rec=read(path)
        assert rec["file"]==digest(data) and rec["case"]==sig(r)
        assert rec["j"]==j and rec["setup"]==setup_id
        sample=Drive(*torch.load(data,map_location="cpu",weights_only=True))
        if restart and j in DEMO:
            again,trace=practice(writers,atlas,i,j,r)
            assert all(torch.equal(x,y) for x,y in zip(sample,again,strict=True))
            assert all(rec[k]==v for k,v in trace.items())
        parts.append(sample)
        hashes.append(digest(path))
        if not j or (j+1)%16==0:
            print(i,"replay" if restart else "collect",j+1,flush=True)
    course=stack(parts)
    assert all(x.shape[0]==PHOTOS and torch.isfinite(x).all() for x in course)
    if not restart:
        save(root/"lessons.json",dict(digests=hashes,setup=setup_id))
    assert read(root/"lessons.json")==dict(digests=hashes,setup=setup_id)
    return course


def start(cfg,k):
    setup("cpu",cfg["seed"]+SEED)
    m=Bounce(k)
    assert sum(p.numel() for p in m.parameters())==cfg["added"]
    opt=torch.optim.AdamW(m.parameters(),lr=cfg["lr"],betas=(cfg["beta1"],cfg["beta2"]),
                          weight_decay=cfg["decay"],foreach=False)
    return m,opt


def restore(h,a,i,k,cfg):
    p=folder(h,a,i)
    assert read(p/"settings.json")==cfg
    r=read(p/(k+".json"))
    assert r["mode"]==k and r["setup"]==sig(cfg) and r["lesson"]==digest(p/"lessons.json")
    ck=check_load(p/(k+"0384.pt"),r["final"],cfg,k,UPDATES)
    field,_=start(cfg,k)
    field.load_state_dict(ck["weights"])
    assert checksum(field)==r["trained"]
    return field.requires_grad_(False).eval()


def prepare(cfg,p,m,opt,k,step):
    out=p/(k+("%04d.pt"%step))
    top=dict(weights=m.state_dict(),optimizer=opt.state_dict(),cpu=torch.get_rng_state(),
             next=step*BATCH,step=step,tag=signature(cfg),arm=k)
    if not out.exists():
        atomic(out,lambda tmp:torch.save(top,tmp))
    snap=check_load(out,digest(out),cfg,k,step)
    second,more=start(cfg,k)
    resume(second,more,snap)
    assert proof(second,more,(),[torch.zeros(1)],[torch.tensor(0)])==proof(
        m,opt,(),[torch.zeros(1)],[torch.tensor(0)])
    assert torch.equal(snap["cpu"],top["cpu"])
    return digest(out)


def fit(root,cfg,k,sample,change):
    m,opt=start(cfg,k)
    i=cfg["seed"]
    visits=torch.tensor(order(i)).view(UPDATES,BATCH)
    shuffled=torch.tensor(assign(i))
    opening=checksum(m)
    initial=time.monotonic()
    log=[]
    def step(j,record=True):
        ix=visits[j-1]
        previous=shuffled[ix] if k=="shuffled" else ix
        opt.zero_grad(set_to_none=True)
        cost,shift=loss(change,m,sample,ix,previous)
        assert torch.isfinite(cost)
        cost.backward()
        if j==1:
            assert not shift.any() and not m.contact.weight.grad.any() and m.back.weight.grad.abs().max()>0
        if j==2:
            assert m.contact.weight.grad.abs().max()>0
        norm=float(torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True))
        trace=gradient(m)
        opt.step()
        if record:
            log.append(dict(j=j,cost=cost.item(),magnitude=shift.square().mean().sqrt().item(),
                norm=norm,grad=trace,weights=checksum(m)))
        return shift,cost.detach(),trace
    def ten(record):
        s,c,g=zip(*(step(j,record) for j in range(101,111)),strict=True)
        return dict(**proof(m,opt,(),s,c),derivative=sig(g))
    for j in range(1,101):
        step(j)
    first=prepare(cfg,root,m,opt,k,100)
    reference=ten(True)
    m,opt=start(cfg,k)
    resume(m,opt,check_load(root/(k+"0100.pt"),first,cfg,k,100))
    assert ten(False)==reference
    for j in range(111,UPDATES+1):
        step(j)
    final=prepare(cfg,root,m,opt,k,UPDATES)
    save(root/(k+".json"),dict(setup=sig(cfg),mode=k,start=opening,early=first,final=final,
                replay=reference,steps=log,trained=checksum(m),lesson=digest(root/"lessons.json"),
                seconds=time.monotonic()-initial))


def run(h,a,i,restart=False):
    data=decks(h)
    cfg=config(h,a,i,data)
    p=folder(h,a,i)
    if not restart:
        p.mkdir(exist_ok=True)
        save(p/"settings.json",cfg)
    assert cfg==read(p/"settings.json")
    writers,atlas=body(h,a,i,data)
    samples=collect(p,sig(cfg),writers,atlas,i,data[0],restart)
    change=writers["ordinary"].net.change
    records={}
    for k in VERSIONS:
        path=p/(k+".json")
        if not restart and not path.exists():
            fit(p,cfg,k,samples,change)
        field=restore(h,a,i,k,cfg)
        rec=read(path)
        assert rec["early"]==digest(p/(k+"0100.pt"))
        assert checksum(field)==rec["steps"][-1]["weights"]
        records[k]=digest(path)
        print(a,i,k,round(rec["steps"][0]["cost"],4),round(rec["steps"][-1]["cost"],4),flush=True)
    result=dict(settings=sig(cfg),lesson=digest(p/"lessons.json"),completed=records)
    if not restart:
        save(p/"result.json",result)
    assert read(p/"result.json")==result
    if restart:
        save(p/"restart.json",dict(receipt=digest(p/"result.json"),repeated=list(DEMO)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("h",type=Path)
    p.add_argument("a",choices=MODELS)
    p.add_argument("i",type=int,choices=(1,2,3))
    p.add_argument("--restart",action="store_true")
    run(**vars(p.parse_args()))
