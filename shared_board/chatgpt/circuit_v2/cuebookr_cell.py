"""CUEBOOKR. A bounded signed contribution at every issued piece.

The two inputs are current activity of the one author and what that author's
three continuous contacts currently read. No planner, question type or answer
is available here. Carry the original CUEBOOK spelling state unchanged.
"""
import torch
from torch import nn

RANK=192
LIMIT=10.
EVIDENCE=3*131


class Current(nn.Module):
    def __init__(self,columns):
        super().__init__()
        self.register_buffer("columns",columns.clone().long())
        n=len(columns)
        assert 1<n<4096 and columns[0]==3 and (columns[1:]>=8).all()
        assert (columns[1:]>columns[:-1]).all() and columns[-1]<4096
        self.activity=nn.Linear(n+1,RANK)
        self.evidence=nn.Linear(EVIDENCE,RANK,bias=False)
        self.terminal=nn.Linear(RANK,n,bias=False)
        nn.init.zeros_(self.terminal.weight)
        self.count=RANK*(n+2+EVIDENCE+n)
        assert sum(t.numel()for t in self.parameters())==self.count

    def sensory(self,raw,first):
        p=raw.float().softmax(-1).index_select(-1,self.columns)
        return torch.cat((p.sqrt(),first.float().reshape(-1,1)),dim=1)

    def forward(self,piece,read):
        a=self.activity(piece).tanh()
        b=self.evidence(read).tanh()
        return LIMIT*torch.tanh(self.terminal(a*b)/LIMIT)

    def add(self,raw,base,choice,first):
        y=self(self.sensory(raw,first),choice[:,1:].flatten(1))
        return base.index_add(1,self.columns,y)


class Joined:
    """Thin adapter for the existing CUEBOOK turn and its on-policy feedback."""
    def __init__(self,reader,current):
        self.reader=reader
        self.current=current

    def gather(self,*args):return self.reader.gather(*args)

    def initial(self,n):return self.reader.initial(n)

    def commit(self,*args):return self.reader.commit(*args)

    def currents(self,raw,optic,choice,first,tails):
        # Only the examiner can supply a second set of read currents.
        actual=choice[:,:4]
        evidence=choice[:,-4:]
        assert choice.shape[1]in (4,8)
        aim,gate,active=self.reader.currents(raw,optic,actual,first,tails)
        if self.current is not None:
            aim=self.current.add(raw,aim,evidence,first)
        return aim,gate,active
