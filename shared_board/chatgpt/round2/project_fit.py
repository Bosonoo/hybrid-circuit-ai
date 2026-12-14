"""W1. Supervision on words and whole demonstrations only. No internal labels."""
import sys
from pathlib import Path
import argparse
import time
import hashlib
import math

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from project import Project,Spoken,StudioStream,TICKS
from project_words import Requests
from picture_book import TRAIN,PROMPTS,COMMENTS,plan,sentence
from lessons import Q,WORK,load_json,save_json
from train import setup,clock,put
from rehearse import Longer
from pulse import count

STEPS = 4800
B = 24
TOTAL = B+12


class Course:
    def __init__(self,d,c,device):
        self.game = Requests(c)
        self.mix = Longer(d,c)
        self.chat = self.mix.normal
        self.caption,self.comment = [np.array([[c.ids(sentence(f,t,(0,1,2))) for f in forms]
                                                for t in TRAIN],np.int32) for forms in (PROMPTS,COMMENTS)]
        self.wires = torch.tensor(c.points(),device=device)
        path,rails = plan(TRAIN)
        self.xy,self.signals = [torch.tensor(arr,device=device) for arr in (path,rails)]
        self.device = device

    def rows(self,j,seed):
        rng = np.random.default_rng([21918,seed,j])
        turns,ink = self.game.game(rng,j,self.chat,B)
        prev = self.mix.batch(seed,j+36000)[:,:15].copy()
        old = rng.integers(len(TRAIN),size=12)
        cols = rng.integers(self.caption.shape[1],size=8)
        prev[:8,-1,:Q] = self.caption[old[:8],cols]
        prev[:8,-1,Q:] = self.game.ack
        prev[8:,-1,:Q] = self.comment[old[8:],rng.integers(self.comment.shape[1],size=4)]
        prev[8:,-1,Q:] = 0  # pen decision only on ordinary M1 comments
        earlier = np.column_stack([B+np.arange(8),np.full(8,14),old[:8]])
        data = np.concatenate((turns,prev),0)
        draw = np.concatenate((ink,earlier))
        return data,draw

    def batch(self,j,seed,h):
        rows,ink = self.rows(j,seed)
        for arr in (rows,ink):
            h.update(arr.tobytes())
        x = self.wires[torch.as_tensor(rows,device=self.device).long()]
        i,t,k = torch.as_tensor(ink,device=self.device).long().T
        pick = i*rows.shape[1]+t
        wants = self.xy.new_zeros(len(x)*rows.shape[1],1)
        wants[pick] = 1.
        return x,pick,wants,self.xy[k],self.signals[None].expand(len(k),-1,-1)


def losses(net,batch):
    x,idx,wants,xy,signals = batch
    fixed = net.physical()
    heard,aim,decide,_ = net.practice(x[:,:,:Q],fixed)
    target = x[:,:,Q:].flatten(0,1)
    lp = net.logprob(heard,target,fixed)
    nll = -(lp*target[...,0].ne(0)).sum(1).view(len(x),-1)
    plan = net.ink.paint(aim[idx]).reshape(len(idx),TICKS,4)
    err = plan[:,:,:2]-xy
    move = err.square().mean()+.25*torch.diff(err,dim=1).square().mean()
    act = F.binary_cross_entropy_with_logits(plan[:,:,2:],signals)
    gate = F.binary_cross_entropy_with_logits(decide,wants)
    return torch.stack((16.*move,act,gate,.65*nll[:B].mean(),.55*nll[B:].mean()))


def fit(name,c,course,device,*,prefix="W1",constructor=Project,steps=STEPS,
        lr=.0023,minimum=.04,speaker=.17,objective=losses):
    seed = int(name[1])
    stem = prefix+"_"+name
    if (WORK/(stem+".pt")).exists():
        print(stem,"already present")
        return
    net = constructor(name[0],c,seed).to(device)
    net.train()
    trainable = [p for p in net.parameters() if p.requires_grad]
    groups = {}
    for k,p in net.named_parameters():
        if p.requires_grad:
            rate = 1. if k.startswith("edit.") else speaker
            if k.endswith((".pair",".rest",".logit_g")):
                rate *= 4.
            groups.setdefault(rate,[]).append(p)
    opt = torch.optim.AdamW([dict(params=v,scale=k) for k,v in groups.items()],
                            lr=lr,weight_decay=.001,fused=device=="cuda")
    h = hashlib.blake2b(digest_size=12)
    meta = dict(name=name,started=clock(),updates=0,trainable=count(net),total=sum(p.numel() for p in net.parameters()),
                state=sum(p.numel() for p in net.start(1)),milestones=[])
    print(clock(),stem,flush=True)
    avg = torch.zeros(5,device=device)
    start = time.perf_counter()
    for k in range(steps):
        rate = lr*min(1.,(k+1)/120.)*(minimum+.5*(1.-minimum)*(1.+math.cos(math.pi*k/steps)))
        for g in opt.param_groups:
            g["lr"] = rate*g["scale"]
        opt.zero_grad(set_to_none=True)
        loss = objective(net,course.batch(k,seed,h))
        loss.sum().backward()
        torch.nn.utils.clip_grad_norm_(trainable,1.)
        opt.step()
        avg += loss.detach()
        if (k+1)%400==0:
            m = (avg/400).tolist()
            assert all(map(math.isfinite,m))
            meta.update(ended=clock(),updates=k+1,practice=h.hexdigest(),elapsed=round(time.perf_counter()-start,3))
            meta["milestones"].append(dict(update=k+1,losses=[round(z,8) for z in m]))
            avg.zero_()
            if k+1==steps:
                put(net,stem,meta)
            save_json(WORK/f"{stem}_train.json",meta)
            print(clock(),stem,k+1,flush=True)


def check(c,course,device):
    assert course.game.cond[0].shape[0]==course.game.cond[1].shape[0]==48
    sizes = []
    h = hashlib.blake2b()
    for j in (1,960,1100,4789):
        data,ink = course.rows(j,2)
        assert data.shape==(36,15,32) and ink.shape==(80,3)
        assert (data>=0).all() and (ink[:,-1]<48).all()
        assert len(set(zip(ink[:,0],ink[:,1])))==80
        for i,time_index,ref in ink[:72]:
            assert np.array_equal(data[i,time_index-1,Q:],course.game.known[ref])
            assert np.array_equal(data[i,time_index,Q:],course.game.ack)
    batch = course.batch(2400,2,h)
    for arm in "CG":
        net = Project(arm,c,2).to(device)
        sizes.append([count(net),sum(p.numel() for p in net.parameters())])
        net.train()
        loss = losses(net,batch)
        loss.sum().backward()
        for k,p in net.named_parameters():
            if p.requires_grad:
                assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max()>0,k
        with torch.inference_mode():
            net.eval()
            system = StudioStream(net,c)
            # Same page in the streaming transition as in whole-session practice.
            seq = batch[0][:3,:,:Q]
            st = net.start(3)
            for q in seq.unbind(1):
                t,_ = net.listen_once(q[:,None],st,None,system.fixed,system.command_fixed,system.ink_fixed)
                st = t.state
            _,_,_,page = net.practice(seq,system.fixed)
            tol = 4e-3 if device=="cuda" else 8e-5
            torch.testing.assert_close(page,st.page,atol=tol,rtol=tol)
            pos = torch.zeros(3,2,device=device)
            move,v,pen,next_state = system.advance(pos,st)
            assert next_state.page is st.page and (next_state.pulse==1).all()
        print(arm,sizes[-1],"one-step equivalence and all gradients checked")
    assert all(abs(q/r-1.)<.01 for q,r in zip(*sizes))
    if device=="cuda":
        print("Peak MB",torch.cuda.max_memory_allocated()/2**20)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--device",default="cuda")
    args = ap.parse_args()
    setup(args.device)
    d = load_json(WORK/"practice.json")
    codec = Spoken(d)
    course = Course(d,codec,args.device)
    if args.names==["check"]:
        check(codec,course,args.device)
    else:
        for name in args.names:
            assert name in [a+s for a in "CG" for s in "123"]
            fit(name,codec,course,args.device)
