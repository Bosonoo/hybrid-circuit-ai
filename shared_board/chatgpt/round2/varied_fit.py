"""Q1R. Varied spoken exchanges through the continuous picture connection."""
from pathlib import Path
import sys
import argparse
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))

from lessons import Q,WORK,load_json
from project import Spoken
from train import setup
from direct_practice import Direct
from alias_model import Blended,load
from social_course import Practice,SOCIAL,FORMS,CODES
from varied_words import MORE,EACH,Varied
from social_fit import (School,GROUP,T,fit,multiplier,check,objective,joint,feed)

STEPS = 10800
BLOCK = ("chat","mix","chat","links","chat","mix")
RATE = .00095
NORMAL = tuple(range(12))
ORDERS = np.array([
    NORMAL,
    (0,1,2,3,6,7,4,5,8,9,10,11),
    (0,1,2,3,4,5,6,7,9,8,10,11),
    (0,1,6,7,2,3,4,5,8,9,10,11),
    (0,1,2,3,4,5,10,6,7,8,9,11),
    (0,2,3,1,4,5,6,7,8,9,10,11),
    (0,1,2,3,4,6,7,10,5,8,9,11),
],dtype=np.int64)
assert all(sorted(v)==list(NORMAL) for v in ORDERS)


class Broader(School):
    def __init__(self,d,c,device,course=Direct):
        super().__init__(d,c,device,course,Varied)
        # Do not rely on a particular length or leading word.
        self.platform = Practice(d,c,{k:v+MORE[k] for k,v in FORMS.items()},
                                 [(a,q+e) for (a,q),e in zip(SOCIAL,EACH,strict=True)])
        self.original = Practice(d,c)
        assert not self.platform.outside and not self.original.outside
        self.table = torch.as_tensor(c.points(),device=device)

    def chat(self,j,seed):
        rng = np.random.default_rng([157399,seed,j])
        # Keep some plain wordings. Vary others at the level of each
        # turn, keeping the same random people and activities within
        # each four-history contrast.
        n = GROUP//4
        mixed = rng.integers(2,size=n)
        act = rng.integers(4,size=n)
        second = (act+rng.integers(1,4,size=n))%4
        who = np.stack([rng.choice(self.new.n,3,False) for _ in range(n)])
        ui = np.arange(GROUP)
        g = ui//4
        ids = ui%4//2*8+np.where(ui%2==0,act[g],second[g])*2+mixed[g]
        topic = rng.random((n,12))
        true = None
        for grammar,threshold in ((self.new,1.),(self.platform,.59),(self.original,.24)):
            pick = rng.integers(grammar.ng,size=(n,12))
            values = grammar.rows[ids[:,None],grammar.table[None],pick[g]]
            true = values if true is None else np.where((topic[g]<threshold)[:,:,None],values,true)
        r,t,k = np.where(true<0)
        true[r,t,k] = self.new.pool[who[g[r],-1-true[r,t,k]]]
        normal = self.mix.normal
        data = self.new.ordinary(rng,(GROUP+8,T))
        plain = self.platform.ordinary(rng,data.shape[:2])
        data = np.where((rng.random(data.shape[:2])<.58)[:,:,None],plain,data)
        filler = normal[rng.integers(len(normal),size=(GROUP,T))]
        data[:GROUP] = np.where((rng.random((GROUP,T))<.78)[:,:,None],filler,data[:GROUP])
        data[:GROUP] = data[4*g].copy()
        time = np.broadcast_to(np.arange(12),(n,12)).copy()
        mask = rng.random((GROUP+8,T,Q))<rng.uniform(.005,.05,size=(GROUP+8,1,1))
        mask[:GROUP] = mask[4*g].copy()
        for u in range(n):
            order = ORDERS[rng.integers(1,len(ORDERS))] if rng.random()<.33 else ORDERS[0]
            style = rng.integers(5)
            if style in (1,2):
                time[u,8:] += int(rng.integers(1,T-11))
            elif style==3:
                time[u] = np.sort(rng.choice(T,12,replace=False))
            elif style==4:
                time[u] += int(rng.integers(1,T-11))
            time[u] = time[u,np.argsort(order)]
        at = time[g]
        data[ui[:,None],at] = true
        return data,at,mask

    def sample(self,mode,j,seed,h):
        # Use a disjoint index range even for the older tasks.
        return super().sample(mode,j+15900,seed,h)


def broader(name,c,device,source):
    return load(name,c,device,source,Blended)


def loss(net,mode,b,forward=joint):
    if mode!="chat":
        return objective(net,mode,b,forward)
    data = b[0]
    fixed = net.physical()
    turn = forward(net,data[:,:,:Q],fixed)[0]
    target = data[:,:,Q:].flatten(0,1)
    logp = net.logprob(turn,target,fixed)
    nll = -(logp*target[...,0].ne(0)).sum(1).view(len(data),T)
    main = nll[:GROUP].gather(1,b[1])
    # Tilt towards whole answers the agent gives low probability.
    # No difficulty, topic, identity, plan or timing target is given.
    weight = 1.+1.8*main.detach()/(1.+main.detach())
    return (.30*nll.mean()+.86*(weight*main).mean()+
            .44*main[:,[5,8,9,10,11]].mean()+.42*nll[GROUP:].mean())


def scale(key):
    if key.startswith("relations."):
        return .64*multiplier(key)
    return multiplier(key)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--source",default="Q1")
    ap.add_argument("--device",default="cuda")
    opt = ap.parse_args()
    setup(opt.device)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    d = load_json(WORK/"practice.json")
    c = Spoken(d)
    ds = Broader(d,c,opt.device)
    if opt.names==["check"]:
        check(ds,c,opt.device,opt.source,loader=broader,objective_fn=loss)
    else:
        for name in opt.names:
            assert name in [a+s for a in "CG" for s in "123"]
            fit(name,c,ds,opt.device,opt.source,STEPS,"Q1R",broader,scale,RATE,loss,BLOCK)
