"""MARGINALIA. A single access current uses only pre-display signals."""
import math
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))

from inset_body import Writing,ROWS,TOTAL,ascii_light,sheets
from polarity_cell import contacts

COST=.10
GAIN=10.
RIDGE=1.
FEATURES=("printed","permission","peak","gap","stop","collision","entropy")
FITS=("learned","wording","shuffle","constant")
ACTIONS=("direct","always","old",*FITS)
EXTRA="reassigned"


def levels(raw,mask):
    assert raw.ndim==2 and raw.shape[1]==4096 and mask.dtype==torch.bool
    p=raw.double().masked_fill(~mask,-torch.inf).softmax(-1)
    p1,p2=p.topk(2).values.unbind(-1)
    entropy=-(p*p.clamp_min(1.e-40).log()).sum(-1)
    out=torch.stack((p1,p1-p2,p[:,3],p.square().sum(-1),entropy),1)
    assert torch.isfinite(out).all()
    return out


def fit(x,gain):
    """Calibration is confined to practice. Distribute the intercept over the fixed bias rail."""
    assert x.ndim==2 and x.shape[1]==len(FEATURES) and gain.shape==(len(x),)
    y=gain.double()-COST
    centre=x.mean(0)
    scale=x.std(0,unbiased=False).clamp_min(.00001)
    norm=(x-centre)/scale
    w=torch.linalg.solve(norm.T @ norm+RIDGE*torch.eye(norm.shape[1],dtype=x.dtype),norm.T @ (y-y.mean()))
    w=w/scale
    bias=y.mean()-centre.dot(w)
    assert torch.isfinite(w).all() and torch.isfinite(bias)
    return [*w.tolist(),float(bias)]


def project(x,w):
    assert len(w)==len(FEATURES)+1
    r=x @ x.new_tensor(w[:-1])+w[-1]
    assert torch.isfinite(r).all()
    return r


def controls(x,benefit,perm):
    assert len(perm)==len(x) and sorted(perm)==list(range(len(x)))
    y=x.clone()
    y[:,2:]=0.
    z=x.clone()
    z[:,2:]=x[perm,2:]
    return dict(learned=fit(x,benefit),wording=fit(y,benefit),
                shuffle=fit(z,benefit),constant=fit(x*0.,benefit))


class Select(Writing):
    def __init__(self,reader,port,pins,field,polarity):
        super().__init__(reader,port,pins,field)
        self.polarity=polarity

    def proposed(self,state,questions):
        # No file getter exists in this part of the transition.
        cue=sheets([self.pins.encode(ascii_light(q)) for q in questions])
        vol=self.polarity(contacts(cue))
        text=[[1,*self.reader.tokens(q),3,2] for q in questions]
        ordinary,body=self.reader.advance(text,state)
        x=torch.cat((vol.double(),levels(ordinary,self.port.mask)),1)
        return x,(ordinary,body,cue.x)

    def admit(self,stage,permit,observe):
        """Contact each permitted sample once. Suppressed views receive no letters."""
        ordinary,body,cue=stage
        assert tuple(permit.shape)==(len(ordinary),) and permit.dtype==torch.bool
        v=[observe(j) if bool(ok) else np.empty(0,dtype=np.int16) for j,ok in enumerate(permit)]
        sheet=self.see(self.start(body),v,False)
        bank=sheet[-1][0]
        gate=permit.float()*GAIN
        attention=self.field.attend(bank.view(-1,ROWS,TOTAL),cue)._replace(enable=gate)
        currents=self.field.currents(attention)
        logits=self.field.combine(ordinary,currents,0)
        assert torch.equal(ordinary[~permit],logits[~permit])
        assert not bool(bank[~permit].ne(0).any())
        active=attention.level[:,None].gt(0.).float()
        current=(bank,attention.value.flatten(1),gate[:,None],attention.release[:,None],active)
        return logits,body+(current,)

    def choose(self,stage,x,weights,observe):
        signal=project(x,weights)
        return signal,self.admit(stage,signal>0.,observe)
