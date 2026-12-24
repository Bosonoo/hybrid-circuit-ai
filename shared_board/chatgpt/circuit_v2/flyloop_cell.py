"""FLYLOOP. Single shared cue reader, sampled RC goal loops and controls."""
import math
import torch
from torch import nn

ARMS = ("local","scramble","broad","cut","vector","gru4","gru49")
CIRCUITS = ARMS[:4]


def wiring(seed):
    # Work on a common integer grid to avoid wrap and symmetry roundoff.
    p = torch.arange(18)
    k = torch.arange(30)
    delta = ((5*p[:,None]-3*k[None,:]+45)%90-45).double() * (math.tau/90)
    strength = torch.exp(-.5*(delta/.25).square())
    outward = (strength / strength.sum(0)).T.contiguous()
    ret = strength / strength.sum(1, keepdim=True)
    # Each group of six columns is identical under a circular row shift.
    gen = torch.Generator().manual_seed(810059 + seed)
    perm = k.clone()
    for j in range(5):
        w = k[j::5]
        while True:
            alt = w[torch.randperm(6,generator=gen)]
            if not (w==alt).any():
                break
        perm[j::5] = alt
    assert sorted(perm.tolist()) == k.tolist() and not (perm == k).any()
    moved = ret[:,perm]
    for axis in (0,1):
        assert torch.allclose(ret.sum(axis),moved.sum(axis),atol=1e-12,rtol=0)
        assert torch.allclose(ret.sort(dim=axis).values,moved.sort(dim=axis).values,atol=1e-12,rtol=0)
    assert int((moved.float()>0).sum())==540 and not torch.equal(moved,ret)
    phi = p.double()*math.tau/18
    tuning = torch.stack([torch.cos(phi),torch.sin(phi)],1)
    return tuning.float(),outward.float(),ret.float(),perm


class Loop(nn.Module):
    def __init__(self,arm,seed):
        super().__init__()
        assert arm in ARMS
        self.arm=arm
        if arm in CIRCUITS:
            self.switch=nn.Sequential(nn.Linear(5,10),nn.Tanh(),nn.Linear(10,10))
            for name,v in zip(("phi","outward","ret","perm"),wiring(seed)):
                self.register_buffer(name,v)
            self.width=49
        elif arm=="vector":
            self.switch=nn.Sequential(nn.Linear(5,6),nn.Tanh(),nn.Linear(6,4))
            self.width=2
        else:
            self.width=int(arm[3:])
            self.cell=nn.GRUCell(7,self.width)
            self.read=nn.Linear(self.width,2)

    def flow(self,x,s=None,link=None):
        """One sequence of simultaneous electrical ticks. s is the entire live state."""
        if s is None:
            s=x.new_zeros(x.shape[1],self.width)
        states=[]
        outs=[]
        if self.arm in CIRCUITS:
            link=link or self.arm
            send=self.outward
            receive=self.ret
            if link=="scramble":
                receive=receive[:,self.perm]
            elif link=="sham":
                receive=receive[:,self.perm]
                send=send[self.perm]
            elif link=="broad":
                receive=torch.full_like(receive,1/30)
            elif link=="cut":
                receive=torch.zeros_like(receive)
            else:
                assert link=="local"
            g=self.switch(x[...,2:]).sigmoid()
            dt=x[...,6:]
            # Fixed preferred directions are an input and output bias.
            u=torch.exp(4*(x[...,:2]@self.phi.T-1))
            drive=3*g[...,0:1]*u
            rates=torch.cat((.25+2*g[...,5:6],.10+1.5*g[...,6:7],1+2*g[...,8:9]),-1)
            p,k,h=s.split([18,30,1],dim=1)
            beta=-torch.expm1(-dt*rates)
            for z,i,r in zip(g.unbind(),drive.unbind(),beta.unbind()):
                P=(i+2.5*z[:,1:2]*(k@receive.T)-2*z[:,3:4]*h).relu().tanh()
                K=(2.5*z[:,2:3]*(p@send.T)-2*z[:,4:5]*h).relu().tanh()
                H=.5*(p.mean(-1,True)+k.mean(-1,True))
                p=p+r[:,0:1]*(P-p)
                k=k+r[:,1:2]*(K-k)
                h=h+r[:,2:3]*(H-h)
                states.append(torch.cat((p,k,h),1))
                outs.append((12/18)*z[:,7:8]*z[:,9:10]*(p@self.phi))
        elif self.arm=="vector":
            # Hold, track and leak compete. No known command mapping.
            assert link is None
            g=self.switch(x[...,2:])
            coeff=g[...,:3].softmax(-1)
            for z,q,w in zip(coeff.unbind(),x[...,:2].unbind(),g[...,3:4].sigmoid().unbind()):
                s=s*z[:,:1]+q*z[:,1:2]
                states.append(s)
                outs.append(s*w)
        else:
            assert link is None
            for q in x.unbind():
                s=self.cell(q,s)
                states.append(s)
                outs.append(self.read(s))
        return torch.stack(outs),torch.stack(states)


def create(arm,seed):
    torch.manual_seed(210623+seed)
    m=Loop(arm,seed)
    assert sum(p.numel() for p in m.parameters())=={
        "vector":64,"gru4":166,"gru49":8626}.get(arm,170)
    return m
