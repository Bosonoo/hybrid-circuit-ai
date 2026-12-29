"""SEESAW. Combine two currents at the visible positions of a single request."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from prompter_cell import Phrase,H,FEATURE,passage,torch


def combine(h,v,w,centre):
    if centre:
        h=h-(w*h).sum(1,True)
        v=v-(w*v).sum(1,True)
    return (w*h*v).sum(1)


class Response(Phrase):
    def __init__(self,centred):
        super().__init__("close")
        self.centred=centred

    def forward(self,obs,cut=False):
        x,_,valid=obs
        z=self.local(x).tanh()*valid.unsqueeze(2)
        a,b=z.chunk(2,2)
        m=passage(x,valid,self.steps,self.style)
        h=torch.cat((m@a,m.transpose(1,2)@b),2)
        rank=self.select(z).squeeze(-1).masked_fill(~valid,-1.e4)
        w=rank.softmax(1).unsqueeze(-1)
        pair=combine(h,z.roll(H//2,2),w,self.centred)
        whole=torch.cat(((w*z).sum(1),(0. if cut else 4.)*pair),1)
        policy=self.intent(whole).log_softmax(-1)
        relation=(w*self.kind(x[:,:,:FEATURE])).sum(1).log_softmax(-1)
        action=torch.cat((policy[:,:2],policy[:,2:]+relation),1)
        site=self.at(z).squeeze(-1)+16.*x[:,:,FEATURE-1]
        return action,rank,site.masked_fill(~valid,-1.e4)


def create(i,arm):
    torch.manual_seed(194983+i*557)
    assert arm.endswith(("product","cov"))
    m=Response(arm.endswith("cov"))
    assert sum(p.numel()for p in m.parameters())==7047
    return m
