"""Compare a fixed dead band on learned write gains during long interruptions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import parcel_world as w
from parcel_route import Routed
from parcel_train import setup
from parcel_cell import State

CHECKS=(0,1,8,64,256,1024)
KINDS=("deny","imagine","mixed")
N=128
DECK=376219


def worlds(n=N,length=1024):
    r=random.Random(DECK)
    cases=[]
    for i in range(n):
        names=r.sample(w.HELD,8)
        others=tuple(v for v in w.HELD if v not in names)
        a,b=r.sample(w.OBJECTS[2:6],2)
        intro=[]
        ask=[]
        for j,obj in enumerate((a,b)):
            vals=(*names[3*j:3*j+3],obj,obj)
            intro.extend(w.paint(r.choice(choice),*vals) for choice in (w.TRANSFER,w.KEPT))
            ask.extend(w.paint(r.choice(choice),*vals) for choice in w.Q)
        r.shuffle(intro)
        correct=r.choice(w.REAL)+w.paint(r.choice(w.TRANSFER),names[6],names[7],names[2],a,a)
        noise=[]
        for _ in range(length):
            u,v=r.sample(others,2)
            episode=w.paint(r.choice(w.TRANSFER),u,v,names[2],a,a)
            denial=r.choice(w.DENY)+episode
            imagine=r.choice(w.WAIT)+episode
            question=w.paint(r.choice(r.choice(w.Q)),u,v,names[2],a,a)
            noise.append(tuple(w.optical(t) for t in (denial,imagine,r.choice((denial,imagine,question)))))
        cases.append((np.stack([w.optical(t) for t in intro+ask+[correct]]),w.answers(names),np.array(noise)))
    return tuple(torch.from_numpy(np.stack(x)) for x in zip(*cases))


class Threshold:
    def __init__(self,active):
        self.active=active
        self.latest=None

    def __call__(self,layer,args,result):
        logits=result[:,192:]
        if self.active:
            gates=.99*torch.sigmoid(logits)
            logits=logits.masked_fill(gates<.5,-torch.inf)
        self.latest=logits
        if self.active:
            return torch.cat((result[:,:192],logits),dim=1)


def ask(net,s,q):
    # Six mutually isolated readouts of the same state. Ignore their writes.
    m,n=q.shape[:2]
    copy=State(*(v.repeat_interleave(n,dim=0) for v in s))
    _,z=net.advance(q.flatten(0,1).unsqueeze(1),copy)
    return z.argmax(-1).reshape(m,n,3)


def row(net,seq,y,st,raw,old,facts,t,differs,openings):
    reply=ask(net,st,seq[:,4:10])
    ok=(reply==y[:,:6]).all(-1)
    updated,_=net.advance(seq[:,10:11],st)
    after=ask(net,updated,seq[:,4:10])
    good=(after==y[:,[6,7,2,3,4,5]]).all(-1)
    delta=(st.bank-raw).flatten(1)
    rel=delta.norm(dim=-1)/raw.flatten(1).norm(dim=-1).clamp(min=1.e-8)
    matched=(facts==y[:,:6]).all(-1)
    assert torch.isfinite(delta).all()
    return dict(events=t,n=len(y),all_six=int(ok.all(-1).sum()),after=int(good.all(-1).sum()),
                changes=int(good[:,:2].all(1).sum()),kept=int(ok[:,2:].sum()),
                original=int(matched[:,2:].sum()),lost=int((matched[:,2:]&~ok[:,2:]).sum()),
                lost_after=int((matched[:,2:]&~good[:,2:]).sum()),
                exact_now=int((st.bank.view(torch.int32)==raw.view(torch.int32)).flatten(1).all(1).sum()),
                exact_all=int((~differs).sum()),positive=int(openings.sum()),eligible=2*t*len(y),
                before_delta=float(rel.mean()),worst=float(rel.max()),
                logits=w.mark(reply.numpy()),post=w.mark(after.numpy()),before=old,final=w.mark(st.bank.numpy()))


def measure(net,seq,y,noise,condition,active):
    n=len(seq)
    cut=Threshold(active)
    anchor,_=net.advance(seq[:,:4],net.start(n))
    token=net.address.register_forward_hook(cut)
    try:
        s,_=net.advance(seq[:,:4],net.start(n))
        if not active:
            assert all(torch.equal(u,v) for u,v in zip(s,anchor))
        frozen=s.bank.clone()
        old=w.mark(frozen.numpy())
        facts=ask(net,s,seq[:,4:10])
        diff=torch.zeros(n,dtype=torch.bool)
        opens=torch.zeros(n,dtype=torch.int64)
        rows=[]
        for j in range(len(noise[0])+1):
            if j in CHECKS:
                rows.append(dict(condition=condition,threshold=int(active),
                     **row(net,seq,y,s,frozen,old,facts,j,diff,opens)))
            if j==noise.shape[1]:
                break
            s,_=net.advance(noise[:,j:j+1],s)
            if j==0 and not active:
                token.remove()
                confirm,_=net.advance(noise[:,:1],anchor)
                assert all(torch.equal(u,v) for u,v in zip(s,confirm))
                token=net.address.register_forward_hook(cut)
            opens+=(.99*torch.sigmoid(cut.latest)>0.).sum(-1)
            diff|=(s.bank.view(torch.int32)!=frozen.view(torch.int32)).flatten(1).any(1)
        return rows
    finally:
        token.remove()


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def run(root,inputs,form,seed):
    setup(seed)
    base=root/("v2routetied"+form.lower()+str(seed)*2)
    proof=json.loads((base/"results.json").read_bytes())
    assert digest(base/"u2400.pt")==proof["checkpoint"]
    net=Routed(form)
    net.load_state_dict(torch.load(base/"u2400.pt",map_location="cpu",weights_only=True)["net"])
    net.eval()
    seq,y,noise=inputs
    info=dict(form=form,seed=seed,origin=proof["checkpoint"],program=digest(Path(__file__)),
              deck=DECK,histories=len(seq),inputs=w.mark(seq.numpy()),names=w.mark(y.numpy()),
              stream=w.mark(noise.numpy()),limit=1024,band=.5)
    path=root/("v2stay"+form.lower()+str(seed))
    path.mkdir()
    start=time.perf_counter()
    scores=[]
    with (path/"attempts.jsonl").open("x") as out:
        for i,kind in enumerate(KINDS):
            for active in (False,True):
                q=measure(net,seq,y,noise[:,:,i],kind,active)
                scores.extend(q)
                for r in q:
                    out.write(json.dumps(r,allow_nan=False)+"\n")
                out.flush()
                print(form,seed,kind,active,*[q[-1][k] for k in ("all_six","after","exact_all","lost")],
                      round(time.perf_counter()-start,2),flush=True)
    with (path/"score.new").open("x") as out:
        json.dump(dict(**info,rows=scores,wall=time.perf_counter()-start),out,allow_nan=False)
    (path/"score.new").rename(path/"score.json")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--seeds",nargs="+",type=int,choices=(1,2,3),default=(1,2,3))
    a=p.parse_args()
    x=worlds()
    for k in a.seeds:
        for f in ("PD4","GP4"):
            run(a.root,x,f,k)
