"""Freeze, branch and test the printed circuit. No teacher prefix in any of its replies."""
from pathlib import Path
from hashlib import sha256
import argparse
import io
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_train import atomic,store,digest,signature
from galley_run import replay,state_distance
from dovetail_train import directory,restore,setup,vector,digest_array,STEPS
from dovetail_sense import runner,stimuli,world,targets,LOCK
from dovetail_cell import perceive,readout,intent,letters,finished,SETTLE,VAL,KEYS,C,A,N,GAIN
from dovetail_cases import deck,BODIES,EPISODES,SINGLE,VARIANTS,verify_deck

PANELS=(*EPISODES,*SINGLE)
CONDITIONS=("actual","sham","exchange","clear","before","once","twice")


def settings(meta,fits):
    return dict(train=signature(meta),fits={k:v["weights"] for k,v in fits.items()},
                lock=LOCK,validation=digest(Path(__file__)),panels=list(PANELS),arms=list(CONDITIONS))


def donor(n):
    assert n%6==0
    t=torch.arange(n)
    return (t//6)*6+(t%6+3)%6


def prefixes(x,paired):
    # Three readings of different questions on exactly one copy of each past.
    # Only numerical rounding due to batching can differ among these copies.
    if not paired:
        assert x.shape[1]==1
        return 0.
    n=len(x)
    assert n%6==0
    shared=x[::3,:-1].repeat_interleave(3,dim=0)
    peak=float((x[:,:-1]-shared).abs().max())
    assert peak<5.e-4,peak
    x[:,:-1]=shared
    return peak


def proposal(contact,x,cycles,paired):
    n=len(x)
    bank=contact.initial(n)
    pre=[]
    # The same earlier charge goes to all three follow-up branches. Retain
    # word contributions only for audit. No contribution enters the next line.
    parts=[]
    for a in x[:,:-1].unbind(1):
        p=contact.activity(a,cycles)
        if paired:
            assert torch.allclose(a,a[::3].repeat_interleave(3,dim=0))
            p=type(p)(*(f[::3].repeat_interleave(3,dim=0) for f in p))
        pre.append(p.action)
        bank=p.carry.unsqueeze(-1)*bank+p.update
        parts=[v*p.carry[:,None,:] for v in parts]+[p.mix]
    return bank,pre,parts


def output(contact,x,bank,pre,parts,cycles,change):
    prior=bank
    if change=="exchange":
        partner=donor(len(x))
        prior=prior[partner]
    elif change=="sham":
        prior=replay(prior)
        assert torch.equal(prior,bank)
    elif change=="clear":
        prior=torch.zeros_like(prior)
    p=contact.activity(x[:,-1],cycles)
    after=p.carry.unsqueeze(-1)*prior+p.update
    use=prior if change=="before" else after
    word=readout(use,p.query)
    logits=torch.stack([*pre,p.action],dim=1)
    assert torch.isfinite(logits).all() and torch.isfinite(word).all()
    if change=="actual":
        route=p.carry*p.query
        prior_weights=[torch.bmm(z,route[:,:,None]).squeeze(-1) for z in parts]
        current=torch.bmm(p.mix,p.query.unsqueeze(-1)).squeeze(-1)
        weights=torch.stack([*prior_weights,current],1)
        # Every unit of read current must be explained by earlier glyph activations.
        recon=(weights[...,None]*x[...,2*C:]).sum((1,2))
        torch.testing.assert_close(GAIN*recon[:,:N*A].reshape(-1,N,A),word,rtol=2.e-5,atol=2.e-5)
    else:
        weights=None
    return logits,word,after,weights


def matrix(contact,x,paired):
    arms=CONDITIONS if paired else ("actual","sham","before","once","twice")
    old,pre,parts=proposal(contact,x,SETTLE,paired)
    saved=old.clone()
    actions=[]
    words=[]
    primary=None
    for change in arms:
        loops={"once":1,"twice":2}.get(change,SETTLE)
        u,v,w=(old,pre,parts) if loops==SETTLE else proposal(contact,x,loops,paired)
        a,b,c,weights=output(contact,x,u,v,w,loops,change)
        if change=="actual":
            primary=(a,b,c,weights)
        if change=="sham":
            assert all(torch.equal(t,r) for t,r in zip(primary[:3],(a,b,c),strict=True))
        if loops==SETTLE:
            assert torch.equal(a,primary[0])
        actions.append(a.softmax(-1))
        words.append(b.argmax(-1))
    assert torch.equal(saved,old)
    results=dict(action=torch.stack(actions).numpy().astype("<f4"),
                 letters=torch.stack(words).numpy().astype("u1"),
                 route=primary[3].numpy().astype("<f4"),
                 glyph=x[...,2*C:2*C+N*A].reshape(*x.shape[:3],N,A).argmax(-1).numpy().astype("u1"))
    return arms,results,primary


def row_replay(actor,bank,net,panel,rows,result):
    # Use the complete rendered picture one line at a time. No targets passed
    # to perceive. Restore the actual state, not just the additional region.
    a,b,z,_=result
    worst=0.
    changed=0
    starts=[0,len(rows)-1]
    prior={}
    if panel in EPISODES:
        starts=list(range(6))+[len(rows)-1]
    for j in starts:
        s=None
        for t in range(len(rows[j]["texts"])):
            px=world(bank,panel,rows,j,t).frame()
            i,w,q=perceive(actor,net,px,s)
            peak=float((i-a[j:j+1,t]).abs().max())
            changed+=int(intent(i)[0].item()!=intent(a[j:j+1,t])[0].item())
            if t+1==len(rows[j]["texts"]):
                if s is not None:
                    if j<6:
                        if j%3==0:
                            prior[j//3]=s
                        ref=prior[j//3]
                        assert state_distance(ref.parent,s.parent)==0. and torch.equal(ref.links,s.links)
                    j1,w1,q1=perceive(actor,net,px,replay(s))
                    assert torch.equal(i,j1) and torch.equal(w,w1) and torch.equal(q.links,q1.links)
                    assert state_distance(q.parent,q1.parent)==0.
                peak=max(peak,float((w-b[j:j+1]).abs().max()),float((q.links-z[j:j+1]).abs().max()))
                changed+=int(not torch.equal(letters(w),letters(b[j:j+1])))
            worst=max(worst,peak)
            s=q
    # Report even a change in an unused letter. Control equality is exact for
    # serial restarts and is recorded independently of parallel batch drift.
    return dict(rechecks=len(starts),restores=len(starts)*int(panel in EPISODES),
                batch_max=worst,batch_changes=changed)


def save(path,data):
    if path.exists():
        with np.load(path,allow_pickle=False) as v:
            assert set(v.files)==set(data) and all(np.array_equal(v[k],data[k]) for k in data)
    else:
        b=io.BytesIO()
        np.savez_compressed(b,**data)
        atomic(path,lambda dest:dest.write_bytes(b.getvalue()))


def panel_check(folder,name,cfg):
    report=folder/(name+".json")
    if not report.exists():
        return False
    r=json.loads(report.read_bytes())
    assert r["settings"]==signature(cfg) and r["panel"]==name and set(r["modes"])==set(VARIANTS)
    for mode,receipt in r["modes"].items():
        assert digest(folder/(name+"_"+mode+".npz"))==receipt["trace"]
    return True


@torch.no_grad()
def run(root,f,i):
    parent=directory(root,f,i)
    folder=parent/"check"
    folder.mkdir(exist_ok=True)
    actor,bank,identity=runner(root,f,i)
    meta=json.loads((parent/"settings.json").read_bytes())
    n=sum(r.numel() for field in actor.net.initial(1) for r in field)
    assert meta==setup(f,i,identity,n)
    contacts={}
    fits={}
    for mode in VARIANTS:
        contacts[mode],fits[mode]=restore(parent,mode,i,signature(meta))
    cfg=settings(meta,fits)
    path=folder/"settings.json"
    if path.exists():
        assert json.loads(path.read_bytes())==cfg
    else:
        store(path,cfg)
    for panel in PANELS:
        if panel_check(folder,panel,cfg):
            continue
        mark=time.monotonic()
        items=deck(panel)
        x,proof=stimuli(actor,bank,panel,items)
        paired=panel in EPISODES
        offset=prefixes(x,paired)
        results={}
        for mode,net in contacts.items():
            arms,trace,actual=matrix(net,x,paired)
            check=row_replay(actor,bank,net,panel,items,actual)
            name=folder/(panel+"_"+mode+".npz")
            save(name,trace)
            results[mode]=dict(**check,trace=digest(name),conditions=list(arms))
            assert digest_array(vector(net))==fits[mode]["weights"]
        store(folder/(panel+".json"),dict(settings=signature(cfg),panel=panel,
             modes=results,exposure=proof,shared=digest_array(x),max_shared=offset,
             seconds=time.monotonic()-mark))
        print(f,i,panel,round(time.monotonic()-mark,1),max(x["batch_changes"] for x in results.values()),
              flush=True)
    summary=dict(settings=signature(cfg),panels={k:digest(folder/(k+".json")) for k in PANELS})
    path=folder/"result.json"
    if path.exists():
        assert json.loads(path.read_bytes())==summary
    else:
        store(path,summary)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("family",choices=BODIES)
    p.add_argument("seed",type=int,choices=(1,2,3))
    a=p.parse_args()
    run(a.root,a.family,a.seed)
