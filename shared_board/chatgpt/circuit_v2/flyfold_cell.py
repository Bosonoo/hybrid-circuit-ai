"""FLYFOLD. Use unchanged participant channels with local GRUs or changed reciprocal wiring."""
import torch
from torch import nn
import flyswap_cell as source

NEW=("bare","tied","hybrid","islands","spaced")
WIDTH=dict(bare=7,tied=7,hybrid=49,islands=49,spaced=49)
N=dict(bare=33,tied=217,hybrid=358,islands=346,spaced=346)
WORK=dict(bare=6*27,tied=6*(9*16+51),hybrid=18*(9*16+51)+30*(7*12+39)+1080,
          islands=8136,spaced=8136)


class Contact(nn.Module):
    def __init__(self,unit,bare=False):
        super().__init__()
        self.front=None if bare else unit.learn[:2]
        self.cell=nn.GRUCell(8 if bare else unit.learn[0].out_features,1)

    def forward(self,prior,incoming,h,stimulus):
        x=torch.cat([incoming[...,None],h.expand_as(prior)[...,None],stimulus],-1)
        if self.front is not None:
            x=self.front(torch.cat((prior[...,None],x),-1))
        shape=prior.shape
        signed=2*prior.reshape(-1,1)-1
        target=self.cell(x.flatten(0,1),signed)
        return .5*(1+target.reshape(shape))


def make(a,i):
    if a in source.ARMS:return source.make(a,i)
    assert a in NEW
    base="slots" if a in ("bare","tied") else "local"
    z=source.make(base,i)
    if a in ("bare","tied","hybrid"):
        z.p=Contact(z.p,a=="bare")
        if a=="hybrid":z.k=Contact(z.k)
    elif a=="islands":
        conn=(torch.arange(18)[:,None]//3==torch.arange(30)[None,:]//5).float()
        z.back.copy_(conn/5)
        z.out.copy_(conn.T/3)
    elif a=="spaced":
        # Each consecutive triplet now addresses 120-degree-spaced sites.
        indices=torch.arange(18).reshape(3,6).T.flatten()
        z.out.copy_(z.out[:,indices])
        z.back.copy_(z.back[indices])
    z.n=sum(v.numel()for v in z.parameters())
    assert z.width==WIDTH[a] and z.n==N[a],(a,z.width,z.n)
    return z
