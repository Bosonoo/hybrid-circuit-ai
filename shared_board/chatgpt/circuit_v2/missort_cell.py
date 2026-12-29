"""Separate strength of the original two pathways without changing any choice of words."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pilothouse_cell as parent
from pilothouse_cell import torch,POWER,ADDR,BITS,WIDTH,F,LINKS

ARMS=("coupled","value","opening","both")
ORIGINAL=parent.offer


def again(s):
    return s+s*(1.-s)


class Return:
    """A temporary experimental replacement at the same return point as PILOTHOUSE."""
    def __init__(self,arm):
        assert arm in ARMS
        self.arm=arm
        self.called=False

    def __call__(self,old,prime,line,order,steps,raw,mode):
        assert mode=="joint" and not self.called
        self.called=True
        v,p,a,s=ORIGINAL(old,prime,line,order,steps,raw,mode)
        active=(steps>0)[:,None]
        self.neutral=bool(((s==0)|(s==1)|~active).all())
        self.entered=bool(((s>0)&active).any())
        strength=torch.where(active,again(s),s)
        assert strength.min()>=0. and strength.max()<=1.
        value,pulse=v,p
        if not self.neutral:
            if self.arm in ("value","both"):
                sites=raw[:,ADDR:ADDR+WIDTH*BITS].reshape(len(v),WIDTH,BITS)
                answer=F.normalize(sites,dim=-1,eps=.05)
                sig=torch.lerp(old[:,WIDTH:2*WIDTH],answer,(strength*active)[:,:,None])
                value=torch.cat((v[:,:WIDTH],sig,v[:,2*WIDTH:]),1)
            if self.arm in ("opening","both"):
                start=parent.change(prime,line,a)
                dest=torch.where(active,line[2:3],line[:1])
                pulse=torch.lerp(start,POWER*dest,strength)
        assert value.isfinite().all() and value.abs().max()<=1.0001
        assert pulse.isfinite().all() and pulse.abs().max()<=POWER
        self.pulse=pulse.detach().clone()
        self.shift=(float((value-v).abs().max()),float((pulse-p).abs().max()))
        return value,pulse,a,s


def observe(record,author,seen):
    """Record the first unadjusted lexical competition. Never change its result."""
    def contact(_,inputs,result):
        if record:return
        assert seen.called
        q=result[0]
        assert q.shape==(1,17) and not inputs[1].count_nonzero()
        record.append(q.detach().clone())
    return author.net.treadle.register_forward_hook(contact)
