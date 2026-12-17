"""R3ROLE. Let a neighboring word inhibit verb contact at one site only."""
from pathlib import Path
import sys
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from rr_cell import Relearn
from lex_cell import Lens,TAGS,HOME,OUT,checksum,store,load,fingerprint
from lex_world import make
from mep_model import packed
from mep_world import WORDS,CHARS

CODE="R3ROLE"
ARMS=("prior","random","left","first")
COUNT=1024


class Inlet(Lens):
    def __init__(self,previous,symbol,weight,kind):
        super().__init__(previous)
        self.kind=kind
        self.register_buffer("symbol",symbol)
        self.register_buffer("weight",weight)

    def row(self,word,frame):
        z=super().row(word,frame)
        if self.kind=="prior":
            return z
        # The tag is over the current word's *use* in this utterance.
        # Do not erase its identity, inhibit an entire memory entry or
        # change what a visual demonstration writes.
        key=packed(word)
        if self.kind=="first":
            # Position-only baseline. In practice the verb always leads.
            inhibit=torch.arange(WORDS)[None]>0
        else:
            prev=F.pad(key[:,:-1],(1,0))
            idx=torch.searchsorted(self.symbol,prev)
            inhibit=(self.symbol[idx]==prev)&(self.weight[idx]>.75)
        gains=z[:,45:54]
        out=z.clone()
        out[:,45:54]=gains.masked_fill(inhibit&z[:,-1:].eq(0),0.)
        return out


def learn(model,seed):
    # Only the same practice utterances. Count how often a word just
    # preceded a terminal that was available before these requests.
    # The name prior exists in the unmodified controller.
    w=make(715781+seed,"practice",COUNT)
    old=packed(w.intro.tokens[:,:,:WORDS,:CHARS])
    x=w.events.tokens[:,:,:WORDS,:CHARS].long()
    key=packed(x)
    familiar=(key[...,None]==old.flatten(1)[:,None,None]).any(-1)
    active=model.wiring.control.candidates(x)&familiar
    left=F.pad(key[:,:,:-1],(1,0))
    legal=key.ne(0)&left.ne(0)
    tokens=left[legal]
    proof=fingerprint((old,key,active))
    unique,index,counts=tokens.unique(return_counts=True,return_inverse=True)
    perm=torch.randperm(index.numel(),generator=torch.Generator().manual_seed(871459+seed))
    credit=active[legal].float()
    result=[]
    for current in (credit,credit[perm]):
        level=torch.zeros(len(unique)).scatter_add_(0,index,current)/(counts+2.)
        result.append(torch.cat((level,torch.zeros(1))))
    return torch.cat((unique,torch.tensor([2**55]))),result,proof


def build(tag):
    model=Relearn(tag,"both")
    parent=checksum(model)
    symbol,levels,digest=learn(model,int(tag[-1]))
    return model,parent,symbol,levels,digest
