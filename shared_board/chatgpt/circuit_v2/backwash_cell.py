"""Frozen examination of transient state and protected deposits. No model parameters."""
import math
import torch

PROTECTED=("mutable","rolling","goal")
SITES=("before","question","cue")


def groups(base,state):
    """Flatten only for measurement. Coordinates address native tensors."""
    depth=base.depth
    independent=hasattr(base,"blocks")
    big=hasattr(base,"deposit")
    assert len(state)==depth+1+2*int(big)
    assert state[-1][0].shape==(12,128) and len(state[-1])==4
    parts={}
    for l,b in enumerate(state[:depth]):
        assert b[0].shape==(12,base.d)
        if independent:
            assert len(b)==1
            parts[l,0]=("recurrent",None)
        else:
            assert len(b)==2 and b[1].shape==b[0].shape
            # At zero added drive, sigmoid(leak)=exp(-1/tau).
            slow=base.layers[l].leak.detach().double().sigmoid()>=math.exp(-1./32.)
            parts[l,0]=("voltage",slow)
            parts[l,1]=("delay",None)
    if big:
        assert state[depth][0].shape==(12,6144)
        assert state[depth+1][0].shape==(12,6144)
        parts[depth,0]=("mutable",None)
        parts[depth,1]=("listener",None)
        parts[depth+1,0]=("rolling",None)
        parts[depth+1,1]=("letter",None)
    for j,n in enumerate(("goal","lag","speaker","level")):
        parts[len(state)-1,j]=(n,None)
    assert set(parts)=={(i,j) for i,x in enumerate(state) for j in range(len(x))}
    return parts


def choices(parts):
    system=[n for n,m in parts.values()]
    modes=["unchanged","all","protected","rest"]
    modes.extend(k for k in PROTECTED if k in system)
    modes.extend(("slow","fast") if "voltage" in system else ("recurrent",))
    return modes


def exchange(recipient,donor,parts,mode):
    assert mode in choices(parts)
    def field(i,j,v):
        name,m=parts[i,j]
        w=donor[i][j]
        assert v.shape==w.shape and v.dtype==w.dtype
        if mode=="all" or mode==name:
            return w
        if mode=="protected" and name in PROTECTED:
            return w
        if mode=="rest" and name not in PROTECTED:
            return w
        if mode in ("slow","fast") and m is not None:
            return torch.where(m if mode=="slow" else ~m,w,v)
        return v
    return tuple(tuple(field(i,j,v) for j,v in enumerate(x)) for i,x in enumerate(recipient))


def changes(a,b,parts):
    for (i,j),(group,m) in parts.items():
        key=("layer%02d"%(i+1)) if group in ("recurrent","voltage","delay") else "other"
        x=a[i][j]
        y=b[i][j]
        assert torch.isfinite(x).all() and torch.isfinite(y).all()
        for family,mask in (((group,None),) if m is None else (("slow",m),("fast",~m))):
            diff=(x.double()-y.double()).abs()
            if mask is not None:
                diff=diff[:,mask]
            width=diff.size(1)
            hits=(diff!=0).sum(1)
            total=diff.sum(1)
            peak=diff.amax(1) if width else total
            yield dict(region=key,kind=family,width=width,changed=int(hits.sum()),
                       affected=int((hits>0).sum()),peak=float(peak.max()),
                       displacement=float(total.sum())),hits,total,peak


def movement(a,b,parts):
    summary=[]
    personal=torch.zeros(12,dtype=torch.long)
    for row,hits,total,peak in changes(a,b,parts):
        if row["kind"] in PROTECTED:
            personal+=hits
        summary.append(row)
    return summary,personal.tolist()
