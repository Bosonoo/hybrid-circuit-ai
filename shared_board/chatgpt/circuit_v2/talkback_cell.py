"""TALKBACK. Only the current owner line, its pre-contact memory and an existing end connection."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import fairlead_cell as control
import streetcar_cell as old
import treadle_cell as recent
from threader_cell import torch,POWER,LINKS

ARMS=("off","across","direct","scope","shuffle","cut")
assert POWER==22. and LINKS[0]==1


def strength(logs):
    energy=logs.softmax(1).square()
    return (energy[:,1]-energy[:,(0,2,3)].amax(1)).clamp_min(0.)[:,None]


def change(prime,line,a):
    return torch.lerp(prime,POWER*line[:1],a)


def connect(prime,layer,bank,seen,observer,arm):
    assert arm in ARMS
    if arm=="off":return prime,None
    # Same numerical inputs as FAIRLEAD. Recompute the two sweeps without writing a second time.
    log,_,_=observer(control.observe(layer,seen,bank),cut=arm=="cut")
    a=strength(log)
    v=change(prime,layer.line,a)
    assert torch.isfinite(v).all()and v.abs().max()<=POWER
    return v,(log,a)


class Console(old.Console):
    def signals(self,net,layer,bank,features,past):
        answer=super().signals(net,layer,bank,features,past)
        before=answer[4]
        after,evidence=connect(before,layer,bank,features,self.observer,self.arm_id)
        # Evidence is visible only to the scorer and never read back into a transition.
        self.last=(before.detach(),after.detach(),evidence)
        return (*answer[:4],after,*answer[5:])


def capture(actor,w,prime):
    # An examiner reconstructs the first RAW preference for comparison to preview.
    a=w.speech
    assert a.previous==2 and w.proposals==0
    net=actor.author.net
    _,logit,_=recent.advance(net,a.v,a.raw,torch.tensor([2]),a.signal,a.mode,a.trace)
    final=recent.project(net.relay,logit+prime,a.raw,a.signal)
    assert final.shape==(1,4096)and final.isfinite().all()
    other=final[:,torch.arange(4096)!=3].amax()
    before,after,evidence=actor.author.last
    assert torch.equal(after,prime)
    if evidence is None:
        decision=-1
        scale=0.
    else:
        log,amp=evidence
        decision=int(log.argmax(1))
        scale=float(amp)
    return dict(decision=decision,scale=round(scale*1.e6),old=round(float(before[0,1])*1.e6),
          moved=int(not torch.equal(prime,before)),new=round(float(prime[0,1])*1.e6),
          gap=round(float(final[0,3]-other)*1.e6),first=int(final.argmax()),
          allowed=int(final.masked_fill(~actor.mask,-torch.inf).argmax()))


class Actor(old.Actor):
    def preview(self,w,prime=None):
        # At most one sample on a newly heard owner message. The result is for logging.
        if prime is not None:self.first=capture(self,w,prime)
        v=super().preview(w,prime)
        if prime is not None:
            assert v.code==self.first["allowed"]
            assert v.invalid==int(not bool(self.mask[self.first["first"]]))
        return v


def coupled(actor,net,arm):
    book=Console(actor.author,"both")
    book.observer=net
    book.arm_id=arm
    return Actor(book,actor.hand,actor.port)
