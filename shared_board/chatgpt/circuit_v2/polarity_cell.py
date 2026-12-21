"""POLARITY. One short-lived signed contact inside the existing word interface."""
import torch
from torch import nn
from torch.nn import functional as F

# Three sample response times, two signed outputs and two rails for every interaction.
TIMES=(.50,.80,.95)
WIDTH=14
LIMIT=64


def contacts(cues):
    x=cues.pieces.flatten(1).long()
    # Read from left to right. No access to the question label, spelling goal,
    # times, role tags or layout coordinates. Remove stop and unused signs.
    present=x.ge(8)
    order=(~present).long().argsort(dim=-1,stable=True)
    y=torch.where(present,x,0).gather(-1,order)
    if y.shape[-1]>LIMIT:
        if bool(y[:,LIMIT:].any()):
            raise ValueError("word interface beyond the calibrated 64-piece limit")
        y=y[:,:LIMIT]
    return F.pad(y,(0,LIMIT-y.shape[-1])).contiguous()


class Polarity(nn.Module):
    def __init__(self,version):
        super().__init__()
        assert version in ("ordered","sorted","shuffled","gru")
        self.kind=version
        self.wires=nn.Embedding(4096,WIDTH,padding_idx=0)
        nn.init.normal_(self.wires.weight,std=.04)
        with torch.no_grad():
            self.wires.weight[:8].zero_()
        if version=="gru":
            self.active=nn.GRU(WIDTH,8,batch_first=True)
            self.out=nn.Linear(8,2)
        else:
            self.bias=nn.Parameter(torch.zeros(2))
            self.rates=nn.Parameter(torch.ones(2,3))
            first=torch.arange(LIMIT)
            delay=first[:,None]-first[None,:]
            decay=torch.tensor(TIMES)
            actual=decay[:,None,None].pow((delay-1).clamp_min(0))
            self.register_buffer("filters",actual*delay.gt(0),persistent=False)
            self.register_buffer("decay",decay,persistent=False)

    def receive(self,x):
        if self.kind=="sorted":
            x=x.masked_fill(x==0,4096).sort(1).values.remainder(4096)
        return self.wires(x).tanh(),x.ne(0).sum(1)

    def forward(self,x):
        w,n=self.receive(x)
        if self.kind=="gru":
            states,_=self.active(w)
            z=states[torch.arange(len(x),device=x.device),(n-1).clamp_min(0)]
            return self.out(z*(n>0)[:,None])
        # A strictly causal triangular product evaluates the exact same
        # recurrence as serial(). The diagonal is identically zero.
        a=w[...,2:].reshape(*x.shape,2,3,2)
        taps=a.permute(0,3,1,2,4).reshape(len(x),3,LIMIT,4)
        prior=torch.matmul(self.filters,taps).reshape(len(x),3,LIMIT,2,2)
        v=prior.permute(0,2,3,1,4)
        orient=v[...,0]*a[...,1]-v[...,1]*a[...,0]
        interaction=(orient.sum(1)*self.rates).sum(-1)
        return self.bias+(w[:,:,:2].sum(1)+interaction)/n.clamp_min(1).sqrt()[:,None]

    def serial(self,x):
        assert self.kind!="gru"
        w,n=self.receive(x)
        prev=w.new_zeros((len(w),2,3,2))
        voltage=w.new_zeros((len(w),2))
        for word in w.unbind(1):
            a=word[:,2:].reshape(-1,2,3,2)
            d=prev[...,0]*a[...,1]-prev[...,1]*a[...,0]
            voltage=voltage+word[:,:2]+(d*self.rates).sum(2)
            prev=prev*self.decay[None,None,:,None]+a
        return self.bias+voltage/n.clamp_min(1).sqrt()[:,None]
