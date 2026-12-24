"""FLYCONTACT. Learn where inputs combine. No identity, clock or order constants."""
import torch
from torch import nn
import flyfold_cell as template

FAMILIES=("slots","tied")
ARMS=("ordinary","together","separate","shift")
TESTS=("together","separate","shift","sham")


def mingle(v,g,a):
    # The same three possible junction currents exist for all new comparisons.
    # Only one feeds the local update. Gradients go through that current.
    together=(v*g).mean(1,keepdim=True)
    separate=v.mean(1,keepdim=True)*g.mean(1,keepdim=True)
    # Shift the gate, leaving the reduction order of v identical at neutral gain.
    shifted=(v*g.roll(1,1)).mean(1,keepdim=True)
    if a=="together":return together
    if a=="separate":return separate
    if a=="shift":return shifted
    assert a=="sham"
    return (g*v).mean(1,keepdim=True)


class Node(nn.Module):
    def __init__(self,i,a,r):
        super().__init__()
        assert a in FAMILIES and r in ARMS[1:]
        self.p=template.make(a,i).p
        self.link=nn.Linear(6,1)
        nn.init.zeros_(self.link.weight)
        nn.init.zeros_(self.link.bias)
        self.route=r
        self.width=7
        self.n=sum(p.numel()for p in self.parameters())
        assert self.n==(218 if a=="slots"else 224)

    def flow(self,x,start=None,route=None):
        s=x.new_zeros((x.shape[1],self.width))if start is None else start
        p,h=s.split([6,1],-1)
        u,v,l=x.split([6,6,4],-1)
        stim=torch.cat((torch.stack((u,v),-1),l.unsqueeze(2).expand(-1,-1,6,-1)),-1)
        g=2*self.link(stim).squeeze(-1).sigmoid()
        states=[]
        logits=[]
        for current,view in zip(g.unbind(),stim.unbind()):
            mean=p.mean(1,keepdim=True)
            incoming=mingle(p,current,route or self.route)
            a1=self.p(p,incoming.expand_as(p),h,view)
            h=h+.9*(mean-h)
            p=a1
            states.append(torch.cat((p,h),-1))
            logits.append(12*p)
        return torch.stack(logits),torch.stack(states)


def make(i,a,r):
    if r=="ordinary":return template.make(a,i)
    return Node(i,a,r)
