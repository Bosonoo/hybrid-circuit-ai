"""MOTIVE. Add a destination current during the existing optical scan.

Each column can be integrated as three sums and one count. It sees neither
boundaries in the meaning of a sentence nor bits for topic, goal or target.
"""
import torch
from torch import nn

from bookplate_cell import Bound,question,optical,last_voltage,LIGHT,P,C

SIZE=120
GAIN=4.


class Goal(nn.Module):
    def __init__(self):
        super().__init__()
        self.volt=nn.Linear(LIGHT,SIZE)
        self.rates=nn.Linear(LIGHT,SIZE)
        self.flow=nn.Linear(SIZE,4)

    def charge(self,signal,valid):
        gate=valid.unsqueeze(-1).to(signal.dtype)
        v=torch.tanh(self.volt(signal))
        g=torch.sigmoid(self.rates(signal))*gate
        # No attention index. The earlier contributions need not be retained.
        return g.sum(1),(v*gate).sum(1),(g*v).sum(1),gate.sum(1)

    def read(self,totals,method):
        g,v,gv,n=totals
        assert method in ("select","spread")
        num=gv if method=="select" else g*v/n.clamp_min(1.)
        return self.flow(GAIN*num/(1.+g))

    def forward(self,signal,valid,method):
        return self.read(self.charge(signal,valid),method)


class Listener(Bound):
    def __init__(self,parent,goal,method):
        super().__init__(parent.net,parent.reader,parent.kind,parent.clear)
        assert self.kind=="live"
        self.goal=goal
        self.method=method

    def scan(self,tokens,prior,viewing):
        if viewing:
            return super().scan(tokens,prior,viewing)
        if not prior:
            prior=(*self.net.initial(1),(None,None,None))
        x=torch.tensor([tokens])
        v,tail=last_voltage(self.net,x,prior[:-1])
        # The existing query still determines the content of a later read.
        z=self.reader.command(question(self.net,x,v,self.reader.shape,self.kind))
        use=optical(self.net,self.reader.shape,x,v,self.kind)
        keep=z.new_zeros(1,P,C)
        levels=self.goal(use,x>=8,self.method).softmax(1)[0]
        return levels,tail+((z,keep,z.new_zeros(1,1)),)
