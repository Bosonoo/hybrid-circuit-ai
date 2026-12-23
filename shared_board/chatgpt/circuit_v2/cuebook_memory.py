"""CUEBOOK. Learn the same sentence contacts and three practice mixtures locally.

This module has no examiner, truth for a held question or provider access.
"""
from pathlib import Path
from hashlib import sha256
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import knotwork_cell as b
import seafold_wire as w

N=131
SPAN=72
GROUPS={"stand":2160,"mix":2160,"timing":SPAN*16,"test":867}


def direct(arrays):
    wanted={"bare":((N,12),"<i2"),"inline":((N,12),"<i2"),
            "labels":((SPAN,16,224),"i1"),"keys":((2160,2),"<i2")}
    for group,n in GROUPS.items():
        wanted[group+"_x"]=((n,10,N),"u1")
        wanted[group+"_r"]=((n,N),"<f4")
    assert set(wanted)==set(arrays)
    for k,(shape,kind) in wanted.items():
        a=arrays[k]
        assert a.dtype==np.dtype(kind) and a.shape==shape and a.flags.c_contiguous
        assert np.isfinite(a).all()
        if k.endswith(("_x","_r")):
            assert (a>=0).all()and(a<=1).all()
        if k in ("bare","inline"):
            assert np.all((a==-1)|((a>=8)&(a<4096))|((a==3)&(k=="bare")))
            assert np.all(((a==3).sum(1)==1)if k=="bare"else(a[:,0]>=8))
        if k=="keys":assert np.all(a>=0) and a[:,0].max()<3 and a[:,1].max()<N
        if k=="labels":assert a.min()==-1 and a.max()==4 and (a>=0).any(-1).all()
    return {k:sha256(a.tobytes()).hexdigest()for k,a in arrays.items()}


def fetch(path):
    with np.load(path,allow_pickle=False)as f:
        arrays={k:f[k]for k in f.files}
    direct(arrays)
    return arrays


def train_contacts(seed,a):
    direct(a)
    net=b.make(seed,"recent",N)
    forms=torch.from_numpy(a["bare"]).long()
    alphabet=b.Letters(forms)
    x=torch.from_numpy(a["stand_x"]).float()
    ages=torch.from_numpy(a["stand_r"])
    y=forms[torch.from_numpy(a["keys"][:,1]).long()]
    opt=torch.optim.Adam(net.parameters(),lr=.02)
    log=[]
    for k in range(360):
        pos=(k%90)*24
        chunk=slice(pos,pos+24)
        opt.zero_grad(set_to_none=True)
        logits=net.select(net.hear(x[chunk]),ages[chunk])
        loss=alphabet.loss(logits,y[chunk])
        loss.backward()
        norm=nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        log.append([float(loss.detach()),float(norm)])
    return net.eval().requires_grad_(False),log


def propagate(net,state):
    m=state[:,1:]
    m=m-torch.diag_embed(m.diagonal(dim1=1,dim2=2))
    u=torch.bmm(m,net.drive.tanh().expand(len(m),-1,-1)).tanh()
    v=torch.bmm(m,u*net.relay.tanh()).tanh()
    return torch.cat((u,v),2)


def train_queries(seed,a,net):
    x=torch.from_numpy(a["mix_x"]).float()
    z=torch.cat([propagate(net,net.hear(t)) for t in x.split(48)])
    labels,y=torch.from_numpy(a["keys"]).long().unbind(1)
    gen=torch.Generator().manual_seed(356912+seed)
    t=nn.Parameter(torch.zeros(3,16))
    opt=torch.optim.Adam([t],lr=.1)
    log=[]
    for epoch in range(3):
        order=torch.randperm(len(x),generator=gen)
        for part in order.split(36):
            opt.zero_grad(set_to_none=True)
            weights=t.softmax(1)[labels[part]]
            selected=(z[part]*weights[:,None]).sum(-1)
            raw=9.*(selected+torch.mm(selected,net.mix))
            loss=F.cross_entropy(raw,y[part])
            loss.backward()
            norm=nn.utils.clip_grad_norm_([t],1.,error_if_nonfinite=True)
            opt.step()
            log.append([float(loss.detach()),float(norm)])
    assert len(log)==180
    return t.detach().softmax(1),log


class Readout(nn.Module):
    """All impulses and spelling continuation are internal. One switch per tick."""
    def __init__(self,a,net,mixtures):
        super().__init__()
        self.net=net
        self.register_buffer("mixtures",mixtures)
        forms=torch.stack([torch.from_numpy(a[k]).long()for k in ("bare","inline")])
        last=int((forms>=0).sum(-1).max())
        self.register_buffer("table",forms[:,:,:last].permute(2,0,1).contiguous())
        ids=forms[forms>=0].unique(sorted=True)
        index=torch.searchsorted(ids,self.table)
        mass=F.one_hot(index,len(ids)).float()*self.table.ge(0)[:,:,:,None]
        self.register_buffer("map",mass.flatten(0,2))
        self.register_buffer("terms",ids)
        self.width=len(ids)+2*N+1
        self.length=last
        self.weights=nn.Linear(self.width,5)
        nn.init.zeros_(self.weights.weight)
        nn.init.zeros_(self.weights.bias)

    def gather(self,x,r):
        state=self.net.hear(x)
        z=propagate(self.net,state)
        short=self.net.select(state,r)
        slopes=[short]
        for q in self.mixtures:
            value=(z*q).sum(-1)
            slopes.append(9.*(value+value@self.net.mix))
        choice=torch.stack(slopes,1).softmax(-1)
        optic=torch.cat((state[:,0],r),-1)
        return optic,choice

    def features(self,logits,optic,first):
        strength=logits.float().softmax(-1).index_select(-1,self.terms).sqrt()
        return torch.cat((strength,optic,first.float().reshape(-1,1)),-1)

    def initial(self,n):
        return self.weights.weight.new_zeros(n,self.length-1,2,N)

    def currents(self,raw,optic,choice,first,tails):
        gate=self.weights(self.features(raw,optic,first)).softmax(-1)
        bare=gate[:,1:2]*choice[:,0]
        loose=(gate[:,2:,None]*choice[:,1:]).sum(1)
        now=torch.stack((bare,loose),1)[:,None]
        active=torch.cat((now,tails),1)
        raise_by=20.*(active.flatten(1)@self.map)
        return raw.index_add(1,self.terms,raise_by),gate,active

    def commit(self,chosen,active):
        return active[:,:-1]*(self.table[None,:-1]==chosen[:,None,None,None])


def rebuild(i,a):
    net,log=train_contacts(i,a)
    mix,curve=train_queries(i,a,net)
    signals=Readout(a,net,mix)
    out=dict(reader=w.flat(net),mixtures=mix.tolist(),memory=log,query=curve,
             columns=signals.width,letters=signals.length,learnt=sum(v.numel() for v in net.parameters())+48,
             gate=sum(v.numel()for v in signals.weights.parameters()))
    return signals,out
