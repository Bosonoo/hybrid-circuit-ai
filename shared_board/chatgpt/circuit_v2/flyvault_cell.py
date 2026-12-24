"""FLYVAULT. A sampled input branch plus local and shared currents inside one transition."""
import torch
from torch import nn
import flyfold_cell as template

METHODS=("store","live")
ROUTES=("pair","shift","plain")
FAMILIES=("slots","tied")
ARMS=tuple(x+"_"+y for x in METHODS for y in ROUTES)
ALTS=("live_pair","store_shift","store_plain","sham")


class Relay(nn.Module):
    def __init__(self,i,a,r):
        super().__init__()
        assert a in FAMILIES and r in ARMS
        self.p=template.make(a,i).p
        self.weight=nn.Parameter(torch.zeros(2))
        self.arm=r
        self.n=sum(q.numel()for q in self.parameters())
        self.width=30
        assert self.n==(213 if a=="slots"else 219)

    def flow(self,x,start=None,route=None):
        s=x.new_zeros((x.shape[1],self.width))if start is None else start
        core,branch,before=s.split((7,7,16),-1)
        timing,route=(route or self.arm).split("_")
        u,v,sign=x.split([6,6,4],-1)
        stim=torch.cat((torch.stack((u,v),-1),sign.unsqueeze(2).expand(-1,-1,6,-1)),-1)
        # Two local conductances start neutral. Timing depends on available light only.
        g=(5*torch.tanh(self.weight[0]*u+self.weight[1]*v)).softmax(-1)
        if route=="shift":g=g.roll(1,-1)
        elif route=="plain":g=0*g+1./6
        else:assert route=="pair"
        state=[]
        for z,view,w in zip(x.unbind(),stim.unbind(),g.unbind()):
            renew=(z-before).abs().amax(-1,keepdim=True)>.5
            if timing=="live":renew=torch.ones_like(renew)
            else:assert timing=="store"
            branch=torch.where(renew,core,branch)
            p,h=branch.split((6,1),-1)
            mean=p.mean(1,keepdim=True)
            msg=mean+((w-1./6)*(p-mean)).sum(1,keepdim=True)
            nxt=self.p(p,msg.expand_as(p),h,view)
            core=torch.cat((nxt,h+.9*(mean-h)),1)
            before=z
            state.append(torch.cat((core,branch,before),1))
        s=torch.stack(state)
        return 12*s[...,:6],s
