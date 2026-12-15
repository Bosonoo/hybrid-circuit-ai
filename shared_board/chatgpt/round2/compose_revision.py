"""Z1R. One training revision. Identical transition at deployment."""
from pathlib import Path
import argparse
import hashlib
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from compose_fit import (FIXED,Spoken,WORK,load_json,setup,open_file,scale,lessons_check,
                         fit,practice,group,check_training,Lessons,Q,batch,new_inputs,objective)
from compose_book import Connections,PETS,B
from lessons import ans,words
from direct_fit import motion,endpoint

STEPS = 15600
BLOCK = ("combine","chat","combine","direct","links","mix","combine","route","combine","chat",
         "mix","combine","links","direct","combine","chat","route","combine","mix","links")
ASK = ("What is my {p}'s name?","What is my {p} called?","Do you remember my {p}'s name?",
       "Can you tell me my {p}'s name?","What did I call my {p}?","Tell me my {p}'s name.")


def load_for(add):
    def loader(name,c,device,prefix):
        net,m = open_file(name,c,device,prefix,add)
        if add:
            with torch.no_grad():
                assert torch.equal(net.sel.bias,net.sel.bias.new_tensor([1.8,0.,0.]))
                net.sel.bias[0] = -1.6
        return net,m
    return loader


class Early(Connections):
    def draw(self,j,seed):
        return super().draw(j,seed) if j>=2400 else super().draw(j%540,seed+11+3*(j//540))


class Revised(Lessons):
    def __init__(self,d,c,device):
        super().__init__(d,c,device)
        self.new = Early(d,c)
        self.request = np.array([[c.ids(t.format(p=p)) for t in ASK] for p in PETS])
        self.reply = np.array([c.ids(ans(d,i),True,template=True) for i in range(2)])
        assert (self.reply==-1).sum()==2
        self.table = torch.as_tensor(c.points(),device=device)

    def own(self,j,seed):
        # Two ordinary requests about names. No associated colour or movement query.
        raw,_,latest,_,_ = self.new.draw(j+212261,seed)
        x = raw[0]
        rng = np.random.default_rng([626118,j,seed])
        ix = np.arange(B)
        pet = rng.integers(2,size=B)
        for pos,who in ((-2,pet),(-1,1-pet)):
            x[:,pos,:Q] = self.request[who,rng.integers(len(ASK),size=B)]
            response = self.reply[who]
            x[:,pos,Q:] = np.where(response==-1,latest[ix,who,None],response)
        assert x.min()>=0 and (x[:,:,Q:]==1).sum()==len(x)*x.shape[1]
        return x

    def sample(self,mode,j,seed,h):
        if mode=="direct":
            x = self.own(j,seed)
            h.update(x.tobytes())
            return self.table[torch.as_tensor(x,dtype=torch.long,device=self.table.device)]
        if mode=="combine":
            return batch(self.new,self.table,j,seed,h)
        return self.earlier.sample(mode,j+97220,seed,h)


def loss(net,mode,b):
    if mode not in ("combine","direct"):
        return objective(net,mode,b)
    direct = mode=="direct"
    if direct:
        x,rgb,index = b,None,None
    else:
        x,rgb,index = new_inputs(b)
    fixed = net.physical()
    turn,goal,drive,_,_,_ = group(net,x[:,:,:Q],fixed,rgb,index,read=True)
    target = x[:,:,Q:].flatten(0,1)
    nll = -(net.logprob(turn,target,fixed)*target[...,0].ne(0)).sum(1).reshape(len(x),-1)
    if direct:
        return .5*nll.mean()+1.5*nll[:,-2:].mean()
    hand,act,velocity = b[2:]
    hard = motion(net,goal,hand,act,velocity)
    soft = motion(net,goal._replace(request=(.2*drive[:,3:]).tanh()),hand,act,velocity)
    return (.7*nll.mean()+1.55*nll[:,-2].mean()+.5*nll[:,-1].mean()+
            1.5*hard[0]+18.*hard[1]+.65*soft[0]+3.*soft[1]+
            2.*endpoint(drive,rgb,hand,act))


def multiplier(k):
    if k.startswith("sel."):
        return .36
    if k.startswith(("relations.attention.","relations.internal.","relations.aperture.",
                     "relations.slope","relations.offset","relations.local.","relations.modulation.")):
        return scale(k)*.14
    if k.startswith("relations.control."):
        return scale(k)*.68
    if k.startswith(("plastic.","think.")):
        return scale(k)*.73
    return scale(k)


def check(ds,c,d,device):
    lessons_check(ds,c)
    for s in (1,2,3):
        for j in (0,222,579,1891,2400,3045,15602):
            x = ds.own(j,s)
            assert np.array_equal(x,ds.own(j,s))
            _,_,latest,_,_ = ds.new.draw(j+212261,s)
            for i,row in enumerate(x):
                for t in (-1,-2):
                    p, = np.flatnonzero((ds.request==row[t,:Q]).all(-1).any(-1))
                    assert row[t,Q:].tolist()==c.ids(ans(d,p).format(v=c.pool[latest[i,p]]),True)
    for add in (False,True):
        check_training(ds,c,device,"Y1R",load_for(add),test=loss)
        for a in "CG":
            net,_ = practice(a+"1",c,device,"Y1R",load_for(add),FIXED)
            sample = ds.sample("direct",15551,1,hashlib.blake2b())
            value = loss(net,"direct",sample)
            value.backward()
            assert value.isfinite() and all(p.grad.isfinite().all() for p in net.parameters() if p.grad is not None)
            if add:
                assert net.sel.weight.grad.abs().max()>0
    print("Revised sources, direct answers and coverage checked")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names",nargs="+")
    p.add_argument("--device",default="cuda",choices=("cpu","cuda"))
    p.add_argument("--source",default="Y1R",choices=("Y1R",))
    p.add_argument("--control",action="store_true")
    a = p.parse_args()
    setup(a.device)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    d = load_json(WORK/"practice.json")
    c = Spoken(d)
    ds = Revised(d,c,a.device)
    if a.names==["check"]:
        check(ds,c,d,a.device)
    else:
        add = not a.control
        for n in a.names:
            assert n in [s+t for s in "CG" for t in "123"]
            fit(n,c,ds,a.device,a.source,add,updates=STEPS,prefix="Z1R" if add else "Z1Ru",
                rate=.00115,objective_fn=loss,block=BLOCK,factors=multiplier,
                loader_override=load_for(add))
