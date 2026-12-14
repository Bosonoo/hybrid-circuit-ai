"""W1R continuation. Same speech and plan targets. No practice on held triples."""
import argparse
from itertools import permutations
from pathlib import Path
import sys
import hashlib
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import Q,WORK,load_json
from project_fit import Course,fit,Spoken,Longer,B,TRAIN,PROMPTS,COMMENTS,sentence,plan,TICKS
from project_words import Requests
from polish_words import forms
from polish import Precise
from scenes import SINGLE,NAMED,FAV,LOOK,TELL,CORRECT,COLOURS
from train import setup
from pulse import count

UPDATES = 7200
COMMANDS = list(SINGLE+FAV+LOOK)+[q.format(v=v) for q in NAMED+(TELL,CORRECT) for v in COLOURS]


class Rich(Course):
    def __init__(self,d,c,device):
        self.game = Requests(c,forms())
        self.mix = Longer(d,c)
        self.chat = self.mix.normal
        orders = list(permutations(range(3)))
        self.caption,self.comment = [np.array([[c.ids(sentence(f,t,o)) for f in lines for o in orders]
                                                for t in TRAIN],np.int32) for lines in (PROMPTS,COMMENTS)]
        self.commands = np.array([c.ids(z) for z in COMMANDS],np.int32)
        self.wires = torch.tensor(c.points(),device=device)
        self.xy,self.signals = [torch.tensor(arr,device=device) for arr in plan(TRAIN)]
        self.device = device

    def rows(self,j,seed):
        r = np.random.default_rng([43854,j,seed])
        data,ink = super().rows(j+54000,seed)
        # Rehearse the earlier pointing commands as pen-up examples. No
        # speech target on these blank displays, just as for M1 comments.
        for time in (0,6,10):
            ix = B+r.permutation(12)[:4]
            data[ix,time,:Q] = self.commands[r.integers(len(self.commands),size=len(ix))]
            data[ix,time,Q:] = 0
        return data,ink


def objective(net,batch):
    x,idx,wants,xy,signals = batch
    fixed = net.physical()
    heard,aim,decide,_ = net.practice(x[:,:,:Q],fixed)
    gold = x[:,:,Q:].flatten(0,1)
    lp = net.logprob(heard,gold,fixed)
    word = -(lp*gold[...,0].ne(0)).sum(1).view(len(x),-1)
    p = net.ink.paint(aim[idx]).reshape(len(idx),TICKS,4)
    err = p[:,:,:2]-xy
    dist = err.square().mean(-1)
    first = (signals[:,:,1]-F.pad(signals[:,:-1,1],(1,0))).clamp_min(0.)
    sharp = (dist.square().mean(1)+1e-12).sqrt().mean()
    movement = 48.*dist.mean()+20.*sharp+44.*(dist*first).sum()/first.sum()+8.*err.diff(dim=1).square().mean()
    act = F.binary_cross_entropy_with_logits(p[:,:,2:],signals)
    gate = F.binary_cross_entropy_with_logits(decide,wants)
    return torch.stack((movement,act,gate,.34*word[:B].mean(),.48*word[B:].mean()))


def check(c,course,device):
    b = course.batch(100,2,hashlib.blake2b())
    assert b[0].shape[:3]==(36,15,16*2) and len(b[1])==80
    assert b[4][:,:,1].diff(dim=1).clamp_min(0.).sum()==80*12
    for arm in "CG":
        model = Precise(arm,c,2).to(device)
        obj = torch.load(WORK/f"W1_{arm}2.pt",weights_only=True,map_location="cpu")
        assert obj["meta"]["trainable"]==count(model) and obj["meta"]["state"]==sum(t.numel() for t in model.start(1))
        assert all(torch.equal(v.cpu(),obj["model"][k]) for k,v in model.state_dict().items())
        model.train()
        terms = objective(model,b)
        terms.sum().backward()
        for k,v in model.named_parameters():
            if v.requires_grad:
                assert v.grad is not None and v.grad.isfinite().all() and v.grad.abs().max()>0,k
        print(arm,count(model),"original tensors, state and gradients checked")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs",nargs="+")
    ap.add_argument("--device",default="cuda")
    args = ap.parse_args()
    setup(args.device)
    d = load_json(WORK/"practice.json")
    c = Spoken(d)
    course = Rich(d,c,args.device)
    if args.runs==["check"]:
        check(c,course,args.device)
    else:
        for name in args.runs:
            assert name in [a+s for a in "CG" for s in "123"]
            fit(name,c,course,args.device,prefix="W1R",constructor=Precise,steps=UPDATES,
                lr=.00135,minimum=.012,speaker=.13,objective=objective)
