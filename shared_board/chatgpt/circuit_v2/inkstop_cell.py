"""INKSTOP. Same author and page bank. Act on the existing release current."""
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from turnpage_cell import RELEASE,handback
from marginalia_cell import GAIN
from inset_cell import sheets
from bookrack_cases import DRAFT,NOTE,WAIT
from bookendr_cell import narrow

MODES=("elect","return","finish","reverse")
CONTROLS=("direct","draft","granted")


def read(w,stage,decisions,observe):
    # Nothing from the examiner is passed into this operation.
    _,_,cue=stage
    images=[observe(j,m) if m!=WAIT else np.empty(0,dtype=np.int16)
            for j,m in enumerate(decisions)]
    eye=sheets([w.pins.encode(x) for x in images])
    mode=torch.tensor(decisions)
    clipped=mode.eq(DRAFT)[:,None,None]
    control=tuple(torch.where(clipped,z,v) for z,v in zip(narrow(*eye),eye,strict=True))
    bank=w.field.deposit(*control)
    permit=mode.ne(WAIT)
    assert not bank[~permit].ne(0.).any()
    raw=w.field.read(bank,cue)
    assert torch.isfinite(raw.release).all()
    return bank,raw,permit


def free(raw,mode):
    ask=raw.release.gt(0)
    if mode=="return":
        ask=torch.ones_like(ask)
    elif mode=="finish":
        ask=torch.zeros_like(ask)
    elif mode=="reverse":
        ask=~ask
    else:
        assert mode=="elect"
    # Always use the unmodified handback on empty observations.
    return ask | raw.level.le(0.)


def deliver(field,stage,context,mode):
    bank,raw,permit=context
    ordinary,body,_=stage
    give=free(raw,mode)
    back=handback(raw._replace(release=torch.full_like(raw.release,RELEASE)),field.currents)
    reading=raw._replace(value=torch.where(give[:,None,None],back.value,raw.value),
       level=torch.where(give,back.level,raw.level),release=torch.where(give,back.release,-back.release),
       enable=permit.float()*GAIN)
    logits=field.combine(ordinary,field.currents(reading),0)
    assert torch.equal(ordinary[~permit],logits[~permit])
    state=(bank.flatten(1),reading.value.flatten(1),reading.enable[:,None],
        reading.release[:,None],reading.level[:,None].gt(0.).float())
    return logits,body+(state,)
