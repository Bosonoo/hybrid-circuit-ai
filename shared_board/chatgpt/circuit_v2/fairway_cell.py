"""One extra arithmetic choice in the writer's existing answer return."""
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import missort_cell as old
from missort_cell import parent,torch,POWER,ADDR,WIDTH,BITS,F

ARMS=("direct","boost","group")


def strength(s,order,steps,arm):
    assert arm in ARMS and s.shape==(len(order),1) and steps.shape==(len(order),)
    if arm=="direct":return s
    if arm=="boost":
        lift=old.again(s)
    else:
        p=order.softmax(1)
        route=p[:,2:].sum(1,True)
        alternate=p[:,:2].amax(1,True)
        lift=torch.maximum(s,route.square()-alternate.square()).clamp_max(1.)
    return torch.where((steps[:,None]>0)&(s>0.)&(s<1.),lift,s)


class Return(old.Return):
    """Change the value and opening together. Do not modify subsequent spelling pulses."""
    def __init__(self,arm):
        assert arm in ARMS
        super().__init__("coupled")
        self.condition=arm

    def __call__(self,old_sites,prime,line,order,steps,raw,mode):
        self.incoming=tuple(t.detach().clone()for t in (old_sites,prime,line,order,steps,raw))
        original,pulse,a,s=super().__call__(old_sites,prime,line,order,steps,raw,mode)
        total=strength(s,order,steps,self.condition)
        assert torch.isfinite(total).all() and (total>=s).all() and total.max()<=1.
        self.new=total.clone()
        if torch.equal(s,total):
            return original,pulse,a,s
        active=(steps>0)[:,None]
        start=parent.change(prime,line,a)
        dest=torch.where(active,line[2:3],line[:1])
        self.pulse=torch.lerp(start,POWER*dest,total)
        sites=raw[:,ADDR:ADDR+WIDTH*BITS].reshape(len(s),WIDTH,BITS)
        answer=F.normalize(sites,dim=-1,eps=.05)
        word=torch.lerp(old_sites[:,WIDTH:2*WIDTH],answer,(total*active)[:,:,None])
        value=torch.cat((original[:,:WIDTH],word,original[:,2*WIDTH:]),1)
        self.shift=float((value-original).abs().max()),float((self.pulse-pulse).abs().max())
        assert torch.isfinite(value).all() and value.abs().max()<=1.0001
        assert torch.isfinite(self.pulse).all() and self.pulse.abs().max()<=POWER
        return value,self.pulse,a,s


def step(previous,fingerprint,author,unit,text,state,arm):
    contact=Return(arm)
    with patch.object(old,"Return",lambda name:contact):
        turn,nxt,scores,telemetry=previous(author,unit,text,state,arm)
    assert contact.called
    telemetry["incoming"]=fingerprint(contact.incoming)
    telemetry["applied"]=round(float(contact.new.item())*1.e6)
    return turn,nxt,scores,telemetry
