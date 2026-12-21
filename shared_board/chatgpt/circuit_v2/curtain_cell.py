"""Change only the per-tick layer update fraction during the measured view."""
from contextlib import contextmanager
import math

import torch
from torch.nn import functional as F

from book_cell import norm
from book_scan import serial

GAINS={"ordinary":1.0,"quarter":.25,"small":.0625,"clamped":0.0}


def attenuate(a,g):
    """Retention given a fraction g of the original discrete step. No time conversion."""
    if not 0<=g<=1:
        raise ValueError(g)
    if g==1:
        return a
    return 1.-g*(1.-a)


def distribution(v):
    v=v.double().flatten()
    assert torch.isfinite(v).all() and (v>=0.).all() and v.numel()
    return dict(least=float(v.min()),p10=float(v.quantile(.1)),median=float(v.quantile(.5)),
                p90=float(v.quantile(.9)),greatest=float(v.max()),mean=float(v.mean()))


def summary(layer,leak,records):
    # Values are from the gain-one path. The source starts with a role
    # marker and ends with a stop, but left padding never advances the state.
    keep=torch.cat([x for x,_ in records],1).double()
    use=torch.cat([m for _,m in records],1)
    assert keep.size(2)==leak.numel() and use.shape==keep.shape[:2]
    assert bool(use.any(1).all()) and ((keep>=0.) & (keep<=1.)).all()
    unit=leak.detach().double()
    tau=1./F.softplus(-unit)
    left=keep.masked_fill(~use.unsqueeze(-1),1.).prod(1)
    factors=keep[use]
    return dict(layer=layer+1,width=unit.numel(),trials=len(left),ticks=int(use.sum()),
                nominal_32=int((tau>=32).sum()),preserve_10=int((left>=.1).sum()),
                preserve_50=int((left>=.5).sum()),entries=left.numel(),
                **{k+"_"+key:v for k,val in (("nominal",tau),("step",factors),("retained",left))
                   for key,v in distribution(val).items()})


def fraction(mod,g,records):
    # Reader.advance emits one active or padding contact per row.
    def advance(x,state,boundary):
        assert x.size(1)==1
        v,lag=state
        inp=norm(x)
        mix=inp+mod.lag.sigmoid()*(lag[:,None,:].masked_fill(boundary,0.)-inp)
        k,d,r=mod.drive(mix).float().chunk(3,-1)
        a=attenuate((k+mod.leak).sigmoid(),g)
        if records is not None:
            records.append((a.detach(),~boundary.squeeze(2)))
        z=serial(a.masked_fill(boundary,0.),(1-a)*torch.tanh(d),v)
        x=x+mod.port(norm(z)*F.silu(r)).float()
        h,p=mod.mix(norm(x)).chunk(2,-1)
        x=x+mod.back(F.silu(h)*p).float()
        return x,(z[:,-1].contiguous(),inp[:,-1].contiguous())
    return advance


def reduced(g):
    def hook(module,inputs,result):
        y,v=result
        assert y.size(1)==1 and v.size(0)==1 and len(inputs)==2
        if g==1.:
            return result
        old=inputs[1]
        updated=torch.lerp(old,v,g)
        return updated.transpose(0,1).contiguous(),updated
    return hook


@contextmanager
def intervene(base,g,measure=False):
    """Local to a disposable inference process. Undo every override even on failure."""
    traces=[]
    modules=[]
    handles=[]
    if g not in GAINS.values() or (measure and g!=1.):
        raise ValueError(g)
    try:
        if hasattr(base,"blocks"):
            for unit in base.blocks:
                handles.append(unit.gate.register_forward_hook(reduced(g)))
        else:
            for layer in base.layers:
                assert "forward" not in vars(layer)
                records=[] if measure else None
                traces.append(records)
                layer.forward=fraction(layer,g,records)
                modules.append(layer)
        yield traces
    finally:
        for handle in handles:
            handle.remove()
        for layer in modules:
            del layer.forward


def see(reader,signals,previous,g,collect=False):
    base=reader.net.base
    with intervene(base,g,collect) as records:
        nxt=reader.advance(signals,previous)[1]
    results=[]
    if collect and records:
        results=[summary(i,unit.leak,records[i]) for i,unit in enumerate(base.layers)]
        assert all(row["ticks"]==sum(map(len,signals)) for row in results)
    if g==0:
        assert all(torch.equal(u[0],w[0]) for u,w in zip(previous[:base.depth],nxt[:base.depth],strict=True))
    return nxt,results
