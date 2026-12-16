"""R3FORK. Learn the relative effect of a physical choice at word contacts."""
from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from fork_world import vocabulary,name_code,STAY,REPLACE
from gesture_model import Unit
from mep_model import spelling

CODE="R3FORK"
TAGS=tuple(f+gate+cost+seed for seed in "123" for f in "CG" for gate in "PI" for cost in "FC")


class Fork(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.independent=arm[1]=="I"
        width=48 if arm[0]=="C" else 38
        terms=vocabulary()
        self.emb=nn.Embedding(len(terms)+2,16,padding_idx=0)
        self.cell=Unit(arm[0],144,width)
        self.emit=nn.Linear(width,10)
        codes=(name_code(list(terms))*(32**torch.arange(12))).sum(1)
        self.register_buffer("code",codes)
        self.register_buffer("steps",torch.arange(16))
        with torch.no_grad():
            self.emb.weight.mul_(.25)

    def lookup(self,chars):
        # Exact full word recognition, even when the far end of the
        # sentence is identical. The position-specific bits go through
        # the learned unit whether or not there is a vocabulary hit.
        code=(chars.long()*(32**torch.arange(12,device=chars.device))).sum(-1)
        match=code[...,None]==self.code
        return torch.where(match.any(-1),match.long().argmax(-1)+2,code.ne(0).long())

    def forward(self,chars,hit,index):
        x=self.emb(index.long()).tanh()
        live=index!=0
        pad=F.pad(x,(0,0,1,1))
        total=x.sum(1,keepdim=True).tanh().expand_as(x)
        ix=self.steps.expand_as(live)
        count=live.sum(1,keepdim=True).clamp_min(1)
        features=torch.stack((hit,hit.any(1,keepdim=True).expand_as(live),chars.ne(0).float().mean(-1),
                 ix==0,ix==count-1,ix/15.,((count-1-ix)/15.).clamp_min(0.),index==1),-1)
        logit=self.emit(self.cell(torch.cat((spelling(chars),pad[:,:-2],x,pad[:,2:],total,features),-1)))
        a,b=logit.masked_fill(~live[...,None],-1.e4).chunk(2,-1)
        if self.independent:
            return a.amax(1)-b.amax(1)
        return (a.softmax(1)*b).sum(1)

    def objective(self,data,credit):
        score=self(*data[:3])
        utility,good=data[3:]
        task=-torch.logsumexp(score.log_softmax(-1).masked_fill(~good,-1.e4),-1).mean()
        relative=(score-score.mean(1,keepdim=True))-(utility-utility.mean(1,keepdim=True))
        calibration=relative.square().mean()
        regret=-utility.gather(1,score.argmax(-1,keepdim=True)).mean()
        return task+credit*.15*calibration,torch.stack((task,calibration,regret)).detach()
