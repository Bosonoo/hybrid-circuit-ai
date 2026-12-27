"""BROADLOOM. End-of-message evidence sensitivity in LOOM. No extra persistent state."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import loom_cell as m
from loom_cell import torch,nn,F


def square(t):
    return t.square().mean(tuple(range(1,t.ndim)))


class Linked(m.Floor):
    def __init__(self,channel,book):
        super().__init__("joint",book)
        assert channel in ("prior","current")
        self.channel=channel
        self.context=nn.Sequential(nn.Linear(12,16),nn.Tanh(),nn.Linear(16,4))
        nn.init.zeros_(self.context[-1].weight)
        nn.init.zeros_(self.context[-1].bias)

    def evidence(self,mem,q,mode):
        # The unnormalised current levels carry information that would be
        # lost if every first answer were normalised before the next read.
        a=(q[:,None,:]@mem).squeeze(1)
        m0=a[:,:m.ADDR]
        u=F.normalize(m0,dim=1,eps=1.e-4)
        b=(u[:,None,:]@mem).squeeze(1)
        first=a[:,m.ADDR:].reshape(-1,m.COUNT,m.BITS)
        second=b[:,m.ADDR:].reshape(-1,m.COUNT,m.BITS)
        levels=torch.stack((square(m0),square(b[:,:m.ADDR]),square(first),square(second),
                square(first[:,0]),square(second[:,0]),square(mem)*m.ADDR,
                (F.normalize(a,dim=1)*F.normalize(b,dim=1)).sum(1)),1)
        return self.context(torch.cat((levels.tanh(),(mode/3.).tanh()),1))

    def forward(self,old,seen,variant="normal"):
        addr,prob,query,mode=self.activity(seen)
        incoming=self.deposit(addr,prob,seen[1])
        memory=(old+incoming).clamp(-1.,1.)
        chosen=old
        if variant=="zero":chosen=torch.zeros_like(old)
        if variant=="sham":chosen=old.clone()
        if variant=="exchange":
            assert len(old)%4==0
            chosen=old[torch.arange(len(old),device=old.device)^2]
        contact=chosen if self.channel=="prior"else incoming
        if variant!="disconnect":mode=mode+self.evidence(contact,query,mode)
        proposal,paths=self.return_signal(chosen,query,mode)
        if variant=="single":proposal=paths[:,0]
        if variant=="double":proposal=paths[:,1]
        return memory,mode,proposal,query
