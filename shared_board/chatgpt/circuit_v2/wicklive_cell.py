"""An output contact holds a bounded decaying trace of its own emitted activity."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from wick import WIDTH,DECAY,contact_order
from midstream_run import TEMP,where,fingerprint

GAIN=1.6


def empty(n):
    return torch.zeros(n,WIDTH,dtype=torch.float64)


def deposit(v,y,live):
    idx=torch.arange(len(v))
    x=v*DECAY
    x[idx,y.clamp_min(0)]+=y.ge(8).double()/64
    return torch.where(live[:,None],x,v)


def first(log):
    v=empty(log.shape[1])
    for y in log[:,:,0]:
        v=deposit(v,y,y.ge(0))
    return v


def pressure(v,p,arm):
    s=((v-p)*32.-.5).clamp_(0.,1.)
    s[:,:8]=0.
    if arm=="shuffled":
        s=s.index_select(1,torch.as_tensor(contact_order()))
    else:
        assert arm=="prior"
    return s


def key(x):
    y,s,live,v=x
    return fingerprint(((y,live,v),*s))


def segment(reader,mask,snap,random,p,arm):
    """No task description or answer is available to the output update."""
    scores,state,live,v=snap
    choices=[]
    perm=torch.as_tensor(contact_order()) if arm=="shuffled" else None
    assert arm in ("shuffled","prior","off")
    for u in random:
        if not live.any():
            break
        t=scores.float()
        if arm!="off":
            s=pressure(v,p,"prior")
            if perm is not None:
                s=s.index_select(1,perm)
            t=t-(s*GAIN).float()
        logits=t.masked_fill(~mask,-torch.inf)
        prob=(logits.double()/TEMP).softmax(-1).cumsum(-1)
        ids=(prob<=u[:,None]).long().sum(-1)
        assert mask[ids].all()
        bad=~mask[t.argmax(-1)]
        choices.append(torch.stack((torch.where(live,ids,-1),bad.long()*live),1))
        next_logits,follower=reader.net(ids[:,None],state)
        scores=next_logits[:,0]
        state=where(live,follower,state)
        v=deposit(v,ids,live)
        live=live & ids.ne(3)
    log=torch.stack(choices) if choices else torch.empty(0,len(live),2,dtype=torch.long)
    return log,(scores,state,live,v)
