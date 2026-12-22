"""Keep the instantaneous stop probability unchanged under repetition pressure."""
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


TOL=1.e-11


def conserve(before,after,mask):
    # Same temperature as the writer. Only the unnormalised stop voltage changes.
    assert mask.ndim==1 and mask[3] and not mask[:3].any() and mask[4:].any()
    content=mask[4:]
    a=before[:,4:].double().masked_fill(~content,-torch.inf)/TEMP
    b=after[:,4:].double().masked_fill(~content,-torch.inf)/TEMP
    target=before[:,3].double()/TEMP-torch.logsumexp(a,dim=-1)
    shifted=after.double()
    shifted[:,3]=TEMP*(target+torch.logsumexp(b,dim=-1))
    return shifted,target.sigmoid()


def segment(reader,mask,snap,random,p,arm,record=None):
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
            t,base=conserve(scores.float(),t,mask)
        logits=t.masked_fill(~mask,-torch.inf)
        prob=(logits.double()/TEMP).softmax(-1).cumsum(-1)
        ids=(prob<=u[:,None]).long().sum(-1)
        assert mask[ids].all()
        if arm!="off":
            delta=float((prob[:,3]-base).abs().max())
            missed=int((ids.eq(3)!=(u<base)).sum())
            if record is not None:
                record["max_delta"]=max(record.get("max_delta",0.),delta)
                for k,z in (("mismatch",missed),("checked",int(live.sum()))):
                    record[k]=record.get(k,0)+z
            assert delta<=TOL and missed==0
        bad=~mask[t.argmax(-1)]
        choices.append(torch.stack((torch.where(live,ids,-1),bad.long()*live),1))
        next_logits,follower=reader.net(ids[:,None],state)
        scores=next_logits[:,0]
        state=where(live,follower,state)
        v=deposit(v,ids,live)
        live=live & ids.ne(3)
    log=torch.stack(choices) if choices else torch.empty(0,len(live),2,dtype=torch.long)
    return log,(scores,state,live,v)
