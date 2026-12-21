"""Three competing destination voltages. This module cannot access jobs, targets, data or screens."""
import torch
from torch import nn
from torch.nn import functional as F

WIDTH=63
STATES={"rc":52,"gru":39}
PARAMETERS={"rc":12223,"gru":12288,"bag":12291,"local":12291}
TOKEN=4096
GAIN=8.
THRESHOLD=.65


def matrix(seed):
    # Regenerable fixed signs, drawn from no training or test rows.
    rng=torch.Generator().manual_seed(7321801+seed*101)
    x=torch.randint(0,2,(TOKEN,WIDTH),generator=rng).float()*2.-1.
    x[0].zero_()
    return x


def inputs(messages,sort=False):
    n=max(map(len,messages))
    assert n>0
    assert all(t and all(8<=w<TOKEN for w in t) for t in messages)
    return torch.tensor([(sorted(t) if sort else list(t))+[0]*(n-len(t)) for t in messages])


def order_contact(sequence):
    """Fixed signed adjacent pairs and triples added to the presence currents."""
    v=torch.zeros(TOKEN+1,dtype=torch.float64)
    v[-1]=1.
    # First-order feature. Identical set representation to the old route.
    v[torch.tensor(sequence)]=1.
    # Noncommuting second and third order contacts. No learned dictionary.
    # The last two codes are local delays confined to this input exposure.
    a=b=0
    for item in sequence:
        if b:
            k=131*b+17*item
            v[k%TOKEN]+=.75*(1.-2.*((k//TOKEN)%2))
        if a:
            k=89*a+241*b+43*item+104729
            v[k%TOKEN]+=.5*(1.-2.*((k//TOKEN)%2))
        a,b=b,item
    return v


def channels(t,kind):
    assert kind in ("local","bag")
    if kind=="local":
        return order_contact(t)
    v=torch.zeros(TOKEN+1,dtype=torch.float64)
    v[-1]=1.
    v[torch.tensor(t)]=1.
    return v


def solve(messages,labels,kind,ridge=.5):
    """Exactly one closed-form fit on each distinct example."""
    assert len(messages)==len(labels)
    x=torch.stack([channels(t,kind) for t in messages])
    y=torch.eye(3,dtype=x.dtype)[torch.tensor(labels)]
    gram=torch.mm(x,x.T)
    gram.diagonal().add_(ridge)
    return torch.mm(x.T,torch.linalg.solve(gram,y))


def affine(messages,pins,kind):
    x=torch.stack([channels(t,kind) for t in messages])
    return GAIN*torch.mm(x,pins)


class Route(nn.Module):
    """Within one luminous input only. Nothing is retained across visits."""
    def __init__(self,kind,seed):
        super().__init__()
        self.kind=kind
        self.h=STATES[kind]
        self.register_buffer("signs",matrix(seed),persistent=False)
        if kind=="rc":
            self.cell=nn.Linear(WIDTH+self.h,2*self.h)
            with torch.no_grad():
                self.cell.bias[:self.h].fill_(-1.)
        else:
            self.cell=nn.GRU(WIDTH,self.h,batch_first=True)
            with torch.no_grad():
                self.cell.bias_ih_l0[self.h:2*self.h].fill_(1.)
                self.cell.bias_hh_l0[self.h:2*self.h].zero_()
        self.pick=nn.Linear(self.h,3)
        assert sum(x.numel() for x in self.parameters())==PARAMETERS[kind]

    def forward(self,ids):
        x=self.signs[ids]
        if self.kind=="rc":
            # One set of conductance contacts split across the visible signal and local feedback.
            w=self.cell.weight
            inp=F.linear(x,w[:,:WIDTH],self.cell.bias)
            h=x.new_zeros(len(x),self.h)
            for obs,t in zip(inp.unbind(1),ids.unbind(1),strict=True):
                rate,target=(obs+F.linear(h,w[:,WIDTH:])).chunk(2,-1)
                h=h+rate.sigmoid()*(target.tanh()-h)*t.ne(0)[:,None]
        else:
            z,_=self.cell(x)
            h=z[torch.arange(len(x)),ids.ne(0).sum(-1)-1]
        return self.pick(h)


def decision(z):
    p=z.double().softmax(-1)
    peak,k=p.max(-1)
    return p,torch.where(peak>=THRESHOLD,k,2)
