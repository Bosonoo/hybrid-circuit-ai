"""A short reversible association inside a running language circuit.

The fast batch path folds the same time-indexed update. The stream monitor
constructs the matrix one word at a time, using six prior contact pairs.
Only letters and original sentence boundaries reach the reader.
"""
from pathlib import Path
import math
import sys
import torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import castlink_cases as c

W=c.WIDTH+1
H=48
D=24
L=6
N=12


def count(m):
    return sum(x.numel() for x in m.parameters())


def inputs(rows):
    return tuple(torch.from_numpy(y)for y in c.signals([s for s,_,_ in rows]))


def targets(rows):
    return torch.tensor([[p,t]for _,p,t in rows],dtype=torch.long)


class LetterLink(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        assert kind in c.MODES[:3]
        self.local=nn.Linear(W,H)
        self.path=nn.Linear(H,3*D+3)
        self.delay=nn.Parameter(torch.zeros(L))
        self.ask=nn.Linear(D,D,bias=False)
        self.person=nn.Linear(D,N)
        self.device=nn.Linear(D,N)
        self.size=D*D+D+L*2*D

    def sense(self,x):
        y=self.local(x).tanh()
        k,v,e,rate=self.path(y).split((D,D,D,3),-1)
        a,b,d=rate.sigmoid().unbind(-1)
        return k.tanh()*a[...,None],v.tanh()*b[...,None],e.tanh()*d[...,None]

    def initial(self,n):
        fresh=self.local.weight.new_zeros
        return fresh(n,D,D),fresh(n,D),fresh(n,L,D),fresh(n,L,D)

    def outer(self,k,v):
        return k[...,None]*v.unsqueeze(-2)

    def step(self,x,z,alive):
        m,e,pk,pv=z
        continuing=(1.-x[:,-1:])[:,:,None]
        u,v,y=self.sense(x)
        weights=self.delay.softmax(0).view(1,L,1)
        pastk=pk*continuing
        pastv=pv*continuing
        a=(pastk*weights).sum(1)
        b=(pastv*weights).sum(1)
        if self.kind=="pool":
            d=(u+a)[:,:,None]+(v+b)[:,None,:]
            d=d/math.sqrt(D)
        else:
            d=self.outer(u,b)
            if self.kind=="both":d=d+self.outer(a,v)
        ready=(m+d,e+y,torch.cat((u[:,None],pastk[:,:-1]),1),
            torch.cat((v[:,None],pastv[:,:-1]),1))
        return tuple(torch.where(alive.view(-1,*([1]*(v.ndim-1))),v,old)
            for v,old in zip(ready,z,strict=True))

    def accumulate(self,x,length):
        # Six strictly previous offsets, truncated by the visible punctuation.
        t=torch.arange(x.size(1),device=x.device)
        active=t[None,:]<length[:,None]
        s=x[:,:,-1].long().cumsum(1)
        delta=t[:,None]-t[None,:]
        eligible=(s[:,:,None]==s[:,None,:])&((delta>0)&(delta<=L))[None]
        weight=self.delay.softmax(0)[(delta-1).clamp(0,L-1)]*eligible
        u,v,y=[a*active[:,:,None]for a in self.sense(x)]
        p=weight@torch.cat((u,v),-1)
        a,b=(p*active[:,:,None]).chunk(2,-1)
        if self.kind=="pool":
            m=((u+a).sum(1)[:,:,None]+(v+b).sum(1)[:,None,:])/math.sqrt(D)
        else:
            m=u.transpose(1,2)@b
            if self.kind=="both":m=m+a.transpose(1,2)@v
        return m,y.sum(1)

    def query(self,e):
        # Exact bounded quantities at the read contacts. No discrete winner used.
        return F.normalize(self.ask(e),dim=-1,eps=.03)

    def resolve(self,m,q):
        echo=(q[:,None]@m)[:,0]
        h=F.normalize(echo,dim=-1,eps=.03)
        return torch.stack((self.person(6.*h),self.device(6.*q)),1)

    def forward(self,x,length,serial=False):
        if serial:
            z=self.initial(len(x))
            for j,w in enumerate(x.unbind(1)):
                z=self.step(w,z,j<length)
            m,e=z[:2]
        else:
            m,e=self.accumulate(x,length)
        q=self.query(e)
        return self.resolve(m,q),m,q


class Reference(nn.Module):
    def __init__(self,ref):
        super().__init__()
        self.kind="gru"
        self.local=ref.local
        cost=count(ref)-count(self.local)
        self.size=min(range(1,256),key=lambda d:abs(cost-3*d*(H+d+2)-2*N*(d+1)))
        self.cell=nn.GRU(H,self.size,batch_first=True)
        self.out=nn.Linear(self.size,2*N)
        assert abs(count(self)-count(ref))<=.02*count(ref)

    def forward(self,x,length,serial=False):
        if serial:
            q=x.new_zeros(1,len(x),self.size)
            for j,w in enumerate(x.unbind(1)):
                _,nextq=self.cell(self.local(w[:,None]).tanh(),q)
                q=torch.where((length>j)[None,:,None],nextq,q)
            h=q[0]
        else:
            z,_=self.cell(self.local(x).tanh())
            h=z[torch.arange(len(x)),length-1]
        return self.out(h).reshape(len(x),2,N),h,h


def model(seed,kind):
    assert seed in (1,2,3)and kind in c.MODES
    torch.manual_seed(c.SALT+seed)
    if kind=="gru":return Reference(LetterLink("both"))
    return LetterLink(kind)
