"""PORTICO. Reuse the same trace, changing only the input used to allocate attention."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import seesaw_cell as old
from seesaw_cell import H,FEATURE,torch,passage,combine

TRAIN=("sum","joint","offset")
CUTS=("cut","misplaced")
PATHS=("local",*TRAIN)
ALL=(*PATHS,*CUTS)


def exchange(h,valid):
    # Packed words precede padding. Rotate the extra trace inside each item.
    size=valid.sum(1,True).clamp_min(1)
    n=torch.arange(h.shape[1],device=h.device)[None,:]
    index=(n+size//2)%size
    return h.gather(1,index[:,:,None].expand_as(h))*valid.unsqueeze(-1)


def selector(z,h,v,mode):
    if mode in ("local","cut"):return z
    if mode=="sum":return z+h
    assert mode in ("joint","offset","misplaced")
    around=h if mode=="joint"else exchange(h,v)
    return z+2.*around*z.roll(H//2,2)


class Listen(old.Response):
    def __init__(self,mode):
        super().__init__(True)
        assert mode in ALL
        self.mode=mode

    def forward(self,obs,cut=False):
        x,_,valid=obs
        z=self.local(x).tanh()*valid.unsqueeze(2)
        a,b=z.chunk(2,2)
        m=passage(x,valid,self.steps,self.style)
        h=torch.cat((m@a,m.transpose(1,2)@b),2)
        rank=self.select(selector(z,h,valid,self.mode)).squeeze(-1).masked_fill(~valid,-1.e4)
        w=rank.softmax(1).unsqueeze(-1)
        pair=combine(h,z.roll(H//2,2),w,True)
        whole=torch.cat(((w*z).sum(1),(0. if cut else 4.)*pair),1)
        policy=self.intent(whole).log_softmax(-1)
        relation=(w*self.kind(x[:,:,:FEATURE])).sum(1).log_softmax(-1)
        action=torch.cat((policy[:,:2],policy[:,2:]+relation),1)
        site=self.at(z).squeeze(-1)+16.*x[:,:,FEATURE-1]
        return action,rank,site.masked_fill(~valid,-1.e4)


def create(i,mode):
    torch.manual_seed(194983+i*557)
    m=Listen(mode)
    assert sum(p.numel()for p in m.parameters())==7047
    return m
