"""R3SLOW. A shared projection learns from active fast conductances.

Personal information crosses a cold boot only in the learned weights of
one linear map per individual. Its gradients are computed analytically.
"""
import argparse
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from spelling_carrier import Carrier,router,restore,load,factory,CARRIER
from spelling_train import save,HOME,OUT,checksum,digest,signature,ROLES
from spelling_test import verify
from memory_session import Session,Player,weights,TAGS

CODE="R3SLOW"
K=24
U=6
BITS=6
M=U+14*BITS
SITES=8
EPS=.002


def signs(dev):
    i=torch.arange(54,device=dev)[:,None]
    b=torch.arange(BITS,device=dev)[None]
    return (((i>>b)&1).float()-.5)*2.


def qnormalize(topic,matrix):
    return F.normalize(topic @ matrix,dim=-1)


def design(cues,links):
    # No labels or answer texts. Equal exposure of each familiar type.
    a=cues.double()
    val,vec=torch.linalg.eigh(a.T @ a)
    z=(vec*(val.clamp_min(0)+EPS).rsqrt()[None]) @ vec.T
    basis=torch.linalg.qr((links.double()-.5).T,mode="reduced").Q.T.contiguous()
    return z.float(),basis.float()


def local_loss(weights,keys,targets):
    return .5*(keys @ weights-targets).square().sum()


def change(weights,keys,targets):
    # Negative gradient of 1/2 ||K W - Y||^2. One update on sleeping.
    return keys.transpose(1,2) @ (targets-keys @ weights)


def latent(letters,native,basis,alphabet):
    z=(letters @ alphabet).flatten(-2)
    return torch.cat([z,(native-.5) @ basis.T],-1)


def decode(z,basis,alphabet):
    signals=z[:,:-U].view(len(z),14,BITS)
    level,j=(signals @ alphabet.T/BITS).max(-1)
    activity=level>.5
    letters=(j[...,None]==torch.arange(54,device=j.device))&activity[:,:,None]
    native=(.5+z[:,-U:] @ basis).clamp(0,1)
    return letters.float(),native,activity[:,0]


class Slow(Carrier):
    def __init__(self,tag,dev,source,params,batch,mode):
        super().__init__(source,dev,router(tag,dev),load(tag,dev),restore(tag,dev))
        self.white,self.basis=params
        if mode=="raw":
            self.white=torch.eye(K,device=dev)
        self.alphabet=signs(dev)
        self.mode=mode
        self.weight=nn.Parameter(torch.zeros(batch,K,M,device=dev),requires_grad=False)

    def initial(self,b):
        state=super().initial(b)
        return (*state,state[12].new_zeros(b,SITES,K))

    def step(self,x,state,extras=None):
        prob,nxt,tape=super().step(x,state[:19])
        clean=state[11]&x.eq(0)
        # The episode boundary also clears eligibility. Learned weights persist.
        return prob,(*nxt,torch.where(clean[:,None,None],0.,state[19])),tape

    def listen(self,state,idx,raw):
        earlier=state[13].index_select(0,idx)
        phrases,code=super().listen(state,idx,raw)
        current=state[13][idx,code]
        was=earlier[torch.arange(len(idx),device=self.dev),code]
        admitted=(current!=was).flatten(1).any(-1)
        topic=state[12].index_select(0,idx)
        state[19][idx,code]=torch.where(admitted[:,None],topic,state[19][idx,code])
        cue=qnormalize(topic,self.white)
        z=(cue[:,None] @ self.weight.index_select(0,idx)).squeeze(1)
        letters,signal,charged=decode(z,self.basis,self.alphabet)
        # Low-priority slow contacts may excite a blank fast row only.
        cold=state[14].index_select(0,idx)&charged&current.flatten(1).sum(1).eq(0)
        if self.mode!="native":
            state[13][idx,code]=torch.where(cold[:,None,None],letters,current)
        if self.mode!="letters":
            bank=state[6].view(-1,6144)
            loc=idx*SITES+code
            bank.index_copy_(0,loc,torch.where(cold[:,None],signal,bank.index_select(0,loc)))
        return phrases,code

    @torch.no_grad()
    def sleep(self,state):
        cues=state[19]
        keys=qnormalize(cues,self.white)
        n=len(keys)
        y=latent(state[13],state[6].view(n,SITES,6144),self.basis,self.alphabet)
        used=keys.square().sum(-1)>.1
        y=y*used[:,:,None]
        # No stored input, labels, reference addresses or optimizer buffer.
        before=local_loss(self.weight,keys,y)
        update=change(self.weight,keys,y)
        self.weight.add_(update)
        state[19].zero_()
        after=local_loss(self.weight,keys,y)
        return dict(eligible=used.sum(-1).tolist(),energy=float(update.norm()),
                    before=float(before),after=float(after),weights=digest(self.weight))


def calibration(tag):
    verify(int(tag[-1]))
    dev="cpu"
    s=Session.__new__(Session)
    s.batch,s.dev=len(ROLES),dev
    s.model=factory(tag,dev)
    s.stream=Player(s.model,s.batch)
    lines=[f"My {role}'s name is {CARRIER}." for role in ROLES]
    reply,caps,heard=s.respond(lines)
    assert not any(caps)
    topic=s.state[12]
    chosen=s.state[9]
    native=s.state[6].view(s.batch,SITES,-1)[torch.arange(s.batch),chosen]
    white,basis=design(topic,native)
    q=qnormalize(topic,white)
    info=dict(tag=tag,practice=signature(lines),voice=signature(reply),heard=signature(heard),
              basis=digest(basis),white=digest(white),ear=checksum(s.model.ear),
              selector=checksum(s.model.router),bridge=checksum(s.model.bridge),
              basis_error=float(((native-.5) @ basis.T @ basis+.5-native).abs().max()),
              residual=float((q @ q.T-torch.eye(len(q))).abs().max()),
              count=len(lines),elements=K*M)
    place=HOME/CODE
    place.mkdir(parents=True,exist_ok=True)
    torch.save(dict(white=white,basis=basis),place/(tag+"_base.pt"))
    save(OUT/CODE/(tag+"_base.json"),info)
    print(tag,info["basis_error"],info["residual"],flush=True)


def get_base(tag,dev):
    info=json.loads((OUT/CODE/(tag+"_base.json")).read_text())
    loaded=torch.load(HOME/CODE/(tag+"_base.pt"),map_location="cpu",weights_only=True)
    assert set(loaded)=={"white","basis"}
    assert all(info[k]==digest(v) and torch.isfinite(v).all() for k,v in loaded.items())
    return loaded["white"].to(dev),loaded["basis"].to(dev)


class Individual(Session):
    @torch.inference_mode()
    def __init__(self,tag,batch,dev="cpu",mode="main",source=None):
        assert mode in ("main","letters","native","raw") and tag in TAGS
        self.tag,self.batch,self.dev=tag,batch,dev
        if source is None:
            source=weights(int(tag[-1]))
        self.model=Slow(tag,dev,source,get_base(tag,dev),batch,mode)
        self.stream=Player(self.model,batch)
        self.clear()

    @torch.inference_mode()
    def replace(self,matrix):
        w=self.model.weight
        assert w.shape==matrix.shape and w.dtype==matrix.dtype and torch.isfinite(matrix).all()
        w.copy_(matrix)
        self.clear()

    @torch.inference_mode()
    def rest(self):
        return self.model.sleep(self.state)


def check():
    torch.manual_seed(153)
    w=torch.randn(4,K,M,requires_grad=True)
    keys=torch.randn(4,SITES,K)
    target=torch.randn(4,SITES,M)
    g,=torch.autograd.grad(local_loss(w,keys,target),w)
    assert torch.allclose(g,-change(w,keys,target),rtol=1.e-6,atol=2.e-5)
    white,basis=design(torch.randn(U,K),torch.rand(U,6144))
    words=F.one_hot(torch.arange(56).remainder(54).view(4,14),54).float()
    words[1,9:]=0.
    words[3]=0.
    alpha=signs("cpu")
    reconstructed,_,on=decode(latent(words,torch.rand(4,6144),basis,alpha),basis,alpha)
    assert torch.equal(words,reconstructed) and on.tolist()==[True,True,True,False]
    print("gradient and symbol projection checked",K*M,"weights",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--fit",nargs="*",choices=TAGS,default=[])
    args=cli.parse_args()
    torch.set_num_threads(1)
    check()
    with torch.inference_mode():
        for tag in args.fit:
            calibration(tag)
