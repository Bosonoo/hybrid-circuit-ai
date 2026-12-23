"""WICKER. Paired conductances, independent sums or a parameter-matched GRU.

The model sees only causal traces of letters and a generic word boundary.
Batch math below reorders sums. The one-event version has no look-ahead.
"""
from pathlib import Path
import sys
import torch
from torch import nn
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
from wicker_cases import WIDTH,ARMS

D=48
R=32
DELAY=3
FALL=.74
INIT=650009


def count(net):return sum(p.numel() for p in net.parameters())
def params(n):return (WIDTH+1)*D+3*n*(D+n+2)+(n+1)*36
def nearest(target):return min(range(1,128),key=lambda n:abs(params(n)-target))


class Native(nn.Module):
    def __init__(self,arm):
        super().__init__()
        assert arm in ARMS[:2]
        self.arm=arm
        self.eye=nn.Linear(WIDTH,D,bias=False)
        self.location=nn.Linear(D,R,bias=False)
        self.event=nn.Linear(D,R,bias=False)
        self.write=nn.Linear(D,2)
        self.take=nn.Sequential(nn.Linear(D*(DELAY+1),R),nn.Tanh(),nn.Linear(R,1))
        self.job=nn.Linear(R,12)
        self.use=nn.Linear(R,24)
        nn.init.constant_(self.write.bias,-1.)
        nn.init.constant_(self.take[-1].bias,-2.6)

    def local(self,x):
        v=(self.eye(x)*2.).tanh()
        k=F.normalize(torch.tanh(self.location(v)),dim=-1,eps=1e-5)
        a,b=self.write(v).sigmoid().chunk(2,-1)
        return v,k,a*k,b*self.event(v).tanh()

    def read(self,m,q):
        job=(q.unsqueeze(1).bmm(m)[:,0]).tanh()
        return torch.cat((self.job(job),self.use(q.tanh())),dim=1)*6.

    def joined(self,m,a,b,n):
        return m if self.arm=="links"else a.unsqueeze(2)*b.unsqueeze(1)/n.clamp_min(1.).unsqueeze(-1)

    def signals(self,x,lengths):
        n,t,_=x.shape
        pos=torch.arange(t,device=x.device)
        allowed=pos[None,:]<lengths[:,None]
        x=x.masked_fill(~allowed[:,:,None],0.)
        y,key,write,event=self.local(x)
        r=pos[:,None]-pos[None,:]-1
        lag=(FALL**r.clamp_min(0).float())*(r>=0)
        recent=torch.matmul(lag,event)*allowed[...,None]
        matrix=torch.bmm(write.transpose(1,2),recent)
        # Pair each key with local evidence only AFTER three more contacts
        # or a final flush. Mask a non-existent key to zero.
        near=torch.cat([F.pad(y,(0,0,0,DELAY))[:,j:j+t]for j in range(DELAY+1)],-1)
        cue=(self.take(near).sigmoid()*key).sum(1)
        bank=self.joined(matrix,write.sum(1),recent.sum(1),lengths[:,None].float())
        return bank,cue

    def forward(self,x,lengths):return self.read(*self.signals(x,lengths))

    def initial(self,n):
        def zero(*shape):return self.eye.weight.new_zeros(n,*shape)
        return (zero(R,R),zero(R),zero(R),zero(1),zero(R),zero(DELAY,D),zero(DELAY,R),zero(R))

    def step(self,z,x,active):
        m,a,b,n,r,y,p,q=z
        word,key,write,event=self.local(x*active)
        values=torch.cat((y,word[:,None]),1)
        keys=torch.cat((p,key[:,None]),1)
        query=q+self.take(values.flatten(1)).sigmoid()*p[:,0]
        return (m+write[:,:,None]*r[:,None,:],a+write,b+r*active,n+active,r*FALL+event,
                    values[:,1:],keys[:,1:],query)

    def stream(self,x,lengths):
        z=self.initial(len(x))
        blank=x.new_zeros(len(x),WIDTH)
        for j in range(x.size(1)+DELAY):
            z=self.step(z,x[:,j]if j<x.size(1)else blank,(j<lengths[:,None]).float())
        m,a,b,n,*_,q=z
        return self.read(self.joined(m,a,b,n),q)

    def state_count(self):return sum(t.numel()for t in self.initial(1))


class Standard(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.arm="gru"
        self.eye=nn.Linear(WIDTH,D)
        self.core=nn.GRU(D,width,batch_first=True)
        self.head=nn.Linear(width,36)
        assert count(self)==params(width)

    def forward(self,x,lengths):
        seq,_=self.core((2.*self.eye(x)).tanh())
        end=seq[torch.arange(len(x)),lengths-1]
        return 6.*self.head(end)

    def stream(self,x,lengths):
        state=self.eye.weight.new_zeros(1,len(x),self.core.hidden_size)
        for j in range(x.size(1)):
            _,nxt=self.core((2.*self.eye(x[:,j:j+1])).tanh(),state)
            state=torch.where((lengths>j)[None,:,None],nxt,state)
        return self.head(state[0])*6.

    def state_count(self):return self.core.hidden_size


def make(i,arm):
    assert i in (1,2,3)and arm in ARMS
    torch.manual_seed(INIT+i)
    base=Native(arm if arm!="gru"else "links")
    if arm!="gru":return base
    n=nearest(count(base))
    torch.manual_seed(INIT+i)
    return Standard(n)
