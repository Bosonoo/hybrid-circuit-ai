"""WORDCURRENT. One shared transition, an optional addition to the sensory drive."""
from pathlib import Path
import hashlib
import sys
import time
import numpy as np
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wordcurrent_cases as task
from wordcurrent_cases import prior,practice_words
from liveinkr_learn import body,unfold,observe,State,objective,training_data
from turnphrase_run import readings,identity

STEPS,BATCH,RATE=600,32,.001
TESTS=("normal","bypass","no_edit","no_query","swap_edit","swap_query")


class Reader(body.Cell):
    def __init__(self,old,variant):
        super().__init__(old.kind)
        self.load_state_dict(old.state_dict(),strict=True)
        self.variant=variant
        self.test="normal"
        assert variant in task.PROTOCOL
        if variant in ("frozen","pulse"):
            self.add=None
            return
        vocabulary=practice_words()
        signs=torch.from_numpy(np.stack(list(map(body.signature,vocabulary))))
        self.register_buffer("contact",signs)
        n=len(vocabulary)
        if variant=="dense":
            # Same nominal width, rank at most 32. No held words or labels.
            g=np.random.default_rng(task.SALT)
            frame=np.linalg.qr(g.normal(size=(n,32)))[0].T
            self.register_buffer("basis",signs @ torch.from_numpy(frame.copy()).float()/32**.5)
        else:
            self.register_buffer("basis",torch.eye(n))
        self.add=nn.Parameter(torch.zeros(n,3*body.LEX))

    def current(self,x):
        # Existing sensory words only. Blank contacts match no learned spelling.
        at=torch.matmul(x[:,:,:32],self.contact.T)
        counts=(at==32).to(x.dtype).sum(1)
        strength=(counts @ self.basis)/counts.sum(1,keepdim=True).clamp_min(1).sqrt()
        return strength @ self.add

    def sense(self,x):
        z,attn=super().sense(x)
        if self.add is None or self.test=="off":
            return z,attn
        plus=self.current(x)
        if self.test=="swap_edit":
            plus=plus.view(-1,2,plus.shape[-1]).flip(1).reshape_as(plus)
        elif self.test=="swap_query":
            plus=plus.view(-1,5,plus.shape[-1]).roll(-1,1).reshape_as(plus)
        else:
            assert self.test=="normal"
        return z+torch.tanh(plus),attn


@torch.no_grad()
def check_initial(net,parent):
    x,v=observe(["",prior.ASK[0],"Do not use Tava.","Adopt Tava.","What did I suggest?"])
    n=len(x)
    s=parent.empty(n)
    for kind in (body.SELF,body.OWNER):
        a=net.tick(x,v,kind,s)
        b=parent.tick(x,v,kind,s)
        assert identity(a[0])==identity(b[0]) and torch.equal(a[1],b[1]) and torch.equal(a[2],b[2])
        s=a[0]
    assert all(torch.equal(a,b) for a,b in zip(parent.sense(x),net.sense(x),strict=True))
    return identity(s)


def learned(parent,variant,i,steps=STEPS):
    net=Reader(parent,variant)
    zero=check_initial(net,parent)
    count=sum(p.numel() for p in net.parameters())
    width=0 if net.add is None else net.add.numel()
    facts=dict(zero=zero,parameters=count,added=width,
           constants=sum(b.numel() for b in net.buffers()),words=len(practice_words()))
    if variant=="frozen":
        return net.eval().requires_grad_(False),facts,[]
    net.local.requires_grad_(False)
    opt=torch.optim.Adam([p for p in net.parameters() if p.requires_grad],lr=RATE,foreach=False)
    history=[]
    lines=[]
    evidence=hashlib.sha256()
    for step,(rows,mask) in enumerate(task.episodes(i),1):
        evidence.update(repr(rows).encode())
        evidence.update(mask.numpy().tobytes())
        data=training_data(rows,None)
        opt.zero_grad(set_to_none=True)
        err=objective(net,data,mask)
        err.backward()
        net.location.weight.grad[-1].zero_()
        net.location.bias.grad[-1].zero_()
        direct=float(net.add.grad.norm()) if net.add is not None else 0.
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        active=float(net.add.detach().norm()) if net.add is not None else 0.
        if step==1 and net.add is not None:
            assert direct>0 and active>0
        lines.append((float(err.detach()),float(norm),direct,
                     len(data[0])+len(data[2]),int(data[0][...,-1].sum()+data[2][...,-1].sum())))
        if step%100==0 or step==steps:
            loss,grad,drive,views,words=np.sum(lines,axis=0)
            history.append(dict(step=step,n=len(lines),loss=loss/len(lines),norm=grad/len(lines),
              direct=drive/len(lines),strength=active,surfaces=int(views),tokens=int(words),seen=evidence.hexdigest()))
            lines=[]
        if step==steps:
            break
    assert step==steps and all(torch.isfinite(x).all() for x in net.parameters())
    assert all(torch.equal(a,b) for a,b in zip(parent.local.parameters(),net.local.parameters(),strict=True))
    assert torch.equal(parent.location.weight[-1],net.location.weight[-1])
    assert torch.equal(parent.location.bias[-1],net.location.bias[-1])
    return net.eval().requires_grad_(False),facts,history


def mode(test,site):
    if test in ("bypass","no_"+site):
        return "off"
    if test=="swap_"+site:
        return test
    return "normal"


@torch.no_grad()
def act(net,trials,deck,test):
    assert test in TESTS
    n=len(trials)
    net.test=mode(test,"start")
    s=net.empty(n)
    warm=deck!="clean"
    if warm:
        start=[prior.UNSEEN[j//2%len(prior.UNSEEN)] for j in range(n)]
        s=net.tick(*observe([""]*n),body.SELF,s)[0]
        s=net.tick(*observe(start),body.OWNER,s)[0]
    first=[t.history[0] for t in trials]
    opening=list(map(prior.opening,first)) if warm else first
    s=net.tick(*observe(opening),body.SELF,s)[0]
    first_hash=identity(s)
    assert all(len(row.history)==2 for row in trials)
    net.test=mode(test,"edit")
    s=net.tick(*observe([t.history[1] for t in trials]),body.OWNER,s)[0]
    anchor=identity(s)
    q=torch.from_numpy(np.stack([body.features(text) for r in trials for text in r.questions]))
    u=unfold(s,5)
    net.test=mode(test,"query")
    p=net.decide(net.sense(q)[0],u)
    v=torch.bmm(p[:,None,2:],u.values).squeeze(1)
    assert identity(s)==anchor
    net.test="normal"
    return first_hash,anchor,p,v


@torch.no_grad()
def evaluate(net,head,w):
    out={}
    for deck in task.PANELS:
        trials=task.scenarios(deck)
        table={}
        for test in (TESTS if net.variant=="word" else TESTS[:1]):
            sig,anchor,p,v=act(net,trials,deck,test)
            if test in ("swap_query","no_query"):
                assert table["normal"]["state"]==anchor
            if test not in ("normal","bypass"):
                assert table["normal"]["intro"]==sig
            table[test]=dict(intro=sig,state=anchor,mask=readings(net,head,w,trials,p,v))
        out[deck]=table
    return out
