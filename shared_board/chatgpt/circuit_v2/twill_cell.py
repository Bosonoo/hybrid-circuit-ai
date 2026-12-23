"""TWILL. Calibrated electrical currents in the original RATTAN writer.

A complete inference path needs only the pulse tables, one frozen region,
one affine calibration and the earlier writer and spelling weights.
"""
from pathlib import Path
import sys
import json
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parent))
import rattan_cell as original
from rattan_cell import LINKS,WIDTH,R,D,DELAY,SENSOR,Writer,read,w
from twoendsr_cell import Shift
import caesura_cell

MEM=(*original.LAYOUT,DELAY+1)
ARMS=("linked","turn","tied","current","gru")
PENALTY=.01


def sensor(h):
    chars=original.alphabet(h)
    table=original.constants(chars)
    raw=json.loads((h/"v2books/edition1/alphabet.json").read_text(encoding="utf8"))["model"]["vocab"]
    marks=table.new_zeros((4096,1))
    for spelling,index in raw.items():
        # The immediately adjacent mark closes the preceding word.
        marks[index+8,0]=float(spelling[0]in ".!?")
    assert not ((marks[:,0]>0)&(table[:,0]==0)).any()
    return torch.cat((table,marks),-1)


def fit(x,y):
    # Ordinary least squares after centring. No penalty on the offset.
    x,y=x.double(),y.double()
    mx,my=x.mean(0),y.mean(0)
    a,b=x-mx,y-my
    eye=torch.eye(a.size(1),dtype=a.dtype,device=a.device)
    m=torch.linalg.solve(a.T @ a+PENALTY*eye,a.T @ b)
    return m.float().contiguous(),(my-mx @ m).float()


def width(region):
    return region.core.hidden_size if region.arm=="gru" else LINKS


def region_model(seed,arm):
    assert arm in ARMS[1:]
    if arm=="gru":
        model=caesura_cell.make(seed,"gru")
    else:model=Shift(arm)
    return model.requires_grad_(False).eval()


def drop(region):
    if region.arm=="gru":del region.head
    else:del region.job,region.use
    return region


def representation(region,words,lengths):
    if region.arm=="gru":
        x,_=region.core((2.*region.eye(words)).tanh())
        return x[torch.arange(len(x)),lengths-1]
    return read(region,*region.signals(words,lengths))


class Contact(nn.Module):
    def __init__(self,region,table):
        super().__init__()
        self.register_buffer("table",table)
        self.region=region
        self.rec=region.arm=="gru"
        self.state=width(region) if self.rec else sum(MEM)
        self.total=SENSOR+self.state+LINKS
        self.convert=nn.Linear(width(region),LINKS)

    def install(self,m,b):
        assert m.shape==self.convert.weight.T.shape and b.shape==(LINKS,)
        with torch.no_grad():
            self.convert.weight.copy_(m.T)
            self.convert.bias.copy_(b)
        return self.requires_grad_(False).eval()

    def initial(self,n):
        return self.table.new_zeros(n,self.total)

    def unpack(self,state):
        m,a,b,n,r,y,p,q,h=state.split(MEM,dim=-1)
        return (m.view(-1,R,R),a,b,n,r,y.view(-1,DELAY,D),p.view(-1,DELAY,R),q,h)

    def word(self,word,state):
        if self.rec:
            _,hidden=self.region.core((2.*self.region.eye(word[:,None])).tanh(),state[None].contiguous())
            return hidden[0]
        z=self.region.step(self.unpack(state),word,torch.ones_like(word[:,:1]))
        return torch.cat([v.flatten(1) for v in z],1)

    def flush(self,state):
        if self.rec:return state
        parts=self.unpack(state)
        blank=state.new_zeros(len(state),WIDTH+1)
        for _ in range(DELAY):
            parts=self.region.step(parts,blank,blank[:,:1])
        m,_,_,_,_,_,_,q,_=parts
        return read(self.region,m,q)

    def forward(self,token,old):
        assert token.shape==(len(old),1)
        x=old.masked_fill((token==0)|(token==1),0.)
        spelling,listening,state,signal=x.split([WIDTH,1,self.state,LINKS],1)
        obs=self.table.index_select(0,token[:,0])
        boundary,keep,new,point=obs.split([1,WIDTH,WIDTH,1],1)
        emit=boundary.bool() & (spelling.amax(-1,keepdim=True)>0.) & listening.bool()
        if emit.any():
            changed=self.word(torch.cat((spelling,point),-1),state)
            state=torch.where(emit,changed,state)
        begin=token.eq(2)
        if begin.any():
            out=self.convert(self.flush(state)).clamp(-1.,1.)
            signal=torch.where(begin,out,signal)
        return torch.cat(((keep*spelling+new)*listening,
                        (listening+token.eq(1))*(~begin),state,signal),1)
