"""STANZA. Replace the filter on the existing product with a neighbouring sentence."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tagline_cell import Edit as Cross,Merged,torch

ARMS=("cross","adjacent","practice","combined")
ALL=("before",*ARMS)


def context(v,x,valid):
    # In Cross, the old input occupies sites 29:68. Its first 32 are lexical.
    start=(v[:,:,29+32+2]>.5)&valid
    index=start.long().cumsum(1)
    previous=index[:,:,None]-index[:,None,:]
    weight=((previous==1)&valid[:,None,:]&valid[:,:,None]).to(x.dtype)
    def blend(w,part):
        length=w.sum(-1,keepdim=True)
        return (w@part)*((1.-.75**length)/length.clamp_min(1.))
    l,r=x.chunk(2,dim=-1)
    return torch.cat((blend(weight,l),blend(weight.transpose(1,2),r)),-1)


class Edit(Cross):
    def __init__(self,mode):
        assert mode in ARMS
        super().__init__("cross")
        self.design=mode

    def forward(self,v,common,valid,original,flat=False,sites=False):
        z=self.receive(v).tanh()
        live=z*valid[:,:,None]
        if self.design in ("adjacent","combined"):
            trace=context(v,live,valid)
        else:
            left,right=live.chunk(2,dim=-1)
            n=z.size(1)
            p=self.contact[:n,:n]
            trace=torch.cat((p@left,p.T@right),-1)
        local=z+2.*(trace*z.roll(16,2))
        offer=common+self.send(local)
        raw=offer[:,:,5]
        if flat:raw=raw*0.
        raw=raw.masked_fill(~valid,-1.e4)
        add=(raw.softmax(1)[:,None]@offer[:,:,:5]).squeeze(1)
        if sites:return original+add,raw,add,offer[:,:,:5]
        return original+add,raw,add
