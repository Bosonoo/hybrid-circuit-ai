"""FILAMENT • an observer for the existing CPU current. No learned components.

Read the actual scan operands and the actual sum returned by the reduction
before normalisation. Recompute the factorisation, independently replay the
scan in double precision and check a closed form at selected read positions.
"""
from contextlib import contextmanager
from unittest.mock import patch
import math
import re
import torch
from torch.overrides import TorchFunctionMode
import book_rivet as br

EPS=5.e-5


def err(x,y):
    assert x.shape==y.shape
    diff=(x.double()-y.double()).abs().max().item()
    assert diff<=EPS,diff
    return diff


class Watch(TorchFunctionMode):
    """Observe the original row sum, never substitute a value."""
    def __init__(self,w,h):
        super().__init__()
        self.shape=(w,h)
        self.raw=[]

    def __torch_function__(self,func,types,args=(),kwargs=None):
        out=func(*args,**(kwargs or {}))
        if (func is torch.Tensor.sum and len(args)>=2 and args[1]==-2
                and args[0].ndim==4 and tuple(args[0].shape[-2:])==self.shape):
            self.raw.append(out)
        return out


@contextmanager
def observer(net):
    assert isinstance(net,br.Rivet) and not net.fast and net.retain
    assert not net.training and "deposit" not in vars(net)
    assert (net.rows,net.width)==(32,192)
    rows=[]
    monitor=Watch(net.rows,net.width)
    original,scan=net.deposit,br.scan

    def save(drive,old,stim,tokens,bank):
        previous,owner=bank
        speaker=br.speakers(tokens,owner)
        v=((speaker>0.)&(tokens>=8))[:,:,None]
        prior=torch.cat((old[:,None],drive[:,:-1]),1)
        key=torch.tanh(net.contacts(prior).float())
        rate=torch.sigmoid(net.rate(drive).float()+net.slow)*v
        b=rate*key
        h=(1.-rate*key.abs()).masked_fill((tokens==0)[:,:,None],0.)
        aligned=net.embedding(net.related[tokens])[...,:net.width]*math.sqrt(net.d)
        value=torch.tanh(.66*br.norm(stim[...,:net.width]+aligned))
        def observe_scan(hold,add,start,fast):
            assert not fast and torch.equal(previous,start)
            assert torch.equal(h[:,:,:,None].expand(*h.shape,net.width).flatten(2),hold)
            assert torch.equal((b[:,:,:,None]*value[:,:,None,:]).flatten(2),add)
            return scan(hold,add,start,fast)
        with patch.object(br,"scan",observe_scan):
            result=original(drive,old,stim,tokens,bank)
        memory,trigger,end=result
        assert torch.equal(memory[:,-1],end[0])
        rows.append(dict(h=h,b=b,value=value,tokens=tokens,initial=previous.view(-1,32,192),
                         matrix=memory.view(*tokens.shape,32,192),trigger=trigger))
        return result

    def address(layer,args,voltage):
        part=rows[-1]
        key=part.pop("trigger")+torch.tanh(voltage.float())
        part["q"]=key*torch.rsqrt(key.square().sum(-1,keepdim=True)+.25)

    hook=net.address.register_forward_hook(address)
    try:
        with patch.object(net,"deposit",save),monitor:
            yield rows
    finally:
        hook.remove()
    for part,raw in zip(rows,monitor.raw,strict=True):
        part["raw"]=raw
        # All steps, including every real reset and padding reset.
        H,B,V,Q=(part[k].double() for k in ("h","b","value","q"))
        bank=part["initial"].double()
        measured=part.pop("matrix")
        peaks=[0.,0.]
        for i in range(H.size(1)):
            bank=H[:,i,:,None]*bank+B[:,i,:,None]*V[:,i,None,:]
            peaks[0]=max(peaks[0],err(bank,measured[:,i]))
            peaks[1]=max(peaks[1],err((bank*Q[:,i,:,None]).sum(1),raw[:,i]))
        part["last"]=measured[:,-1].clone()
        part["matrix_error"],part["echo_error"]=peaks


def outside(mask,start):
    # Match number of input pieces, prefer pieces immediately before the word.
    assert mask.shape==start.shape and (mask.sum(1)>0).all()
    usable=start & ~mask
    assert (usable.sum(1)>=mask.sum(1)).all()
    pos=torch.arange(start.size(1))
    gap=(pos[None,:]-mask.long().argmax(-1,keepdim=True))
    score=(gap.abs()*2+(gap>0).long()).masked_fill(~usable,10**8)
    chosen=score.argsort(1).argsort(1)<mask.sum(1,keepdim=True)
    assert (chosen&~usable).sum()==0
    return chosen


def regions(reader,rows,tokens):
    target=torch.zeros_like(tokens,dtype=torch.bool)
    for i,r in enumerate(rows):
        s=r["text"]
        (found,)=re.finditer(r"(?<![A-Za-z])"+re.escape(r["expected"])+r"(?![A-Za-z])",s,re.I)
        a,b=found.span()
        code=reader.codec.encode(s)
        k=tokens.size(1)-len(code.ids)-1
        assert k>=2 and tokens[i,:k].tolist()==[0]*(k-1)+[1]
        assert tokens[i,k:-1].tolist()==[j+8 for j in code.ids] and tokens[i,-1]==3
        covered=set()
        for j,(lo,hi) in enumerate(code.offsets):
            if lo<b and hi>a:
                assert not s[lo:a].strip() and not s[b:hi].strip()
                target[i,k+j]=True
                covered.update(range(max(a,lo),min(b,hi)))
        assert covered==set(range(a,b))
    return target,outside(target,tokens>=8)


def terms(h,b):
    # Product strictly AFTER s. Includes h[0] for the old initial term.
    assert h.shape==b.shape and (h>=0).all() and (h<=1).all()
    inclusive=torch.cumprod(h.flip(1),1).flip(1)
    future=torch.cat((inclusive[:,1:],torch.ones_like(h[:,:1])),1)
    return inclusive[:,0],b*future


def total(vec):
    return vec.flatten(1).norm(dim=1)


def keep(x,y):
    """Zero ratio for no energy. Report underlying scales for identification."""
    return torch.where(y>0,x/y,torch.zeros_like(x))


def read(parts,focus,extent=None):
    """Decompose a read that can differ in position per example in the batch."""
    assert len(parts)>0
    for a,b in zip(parts,parts[1:]):
        assert torch.equal(a["last"],b["initial"])
    start=parts[0]["initial"].double()
    h,b,v,q,raw=[torch.cat([p[k] for p in parts],1).double()
                    for k in ("h","b","value","q","raw")]
    n,t,r=h.shape
    if extent is None:
        extent=torch.full((n,),t,dtype=torch.long)
        reference=parts[-1]["last"]
    else:
        ends=torch.tensor([p["b"].shape[1] for p in parts]).cumsum(0)
        sel=extent[:,None]==ends[None,:]
        assert sel.sum(1).eq(1).all()
        reference=torch.stack([parts[j]["last"][i] for i,j in enumerate(sel.long().argmax(1))])
    ix=(torch.arange(n),extent-1)
    q=q[ix]
    blank=torch.arange(t)[None,:]>=extent[:,None]
    h=h.masked_fill(blank[...,None],1.)
    b=b.masked_fill(blank[...,None],0.)
    base,f=terms(h,b)
    initial=base[...,None]*start
    matrix=initial+f.transpose(1,2)@v
    coeff=(q[:,None,:]*f).sum(2)
    each=coeff[...,None]*v
    carry=(q[...,None]*initial).sum(1)
    echo=carry+each.sum(1)
    test=dict(closed_bank=err(matrix,reference),closed_echo=err(echo,raw[ix]))
    mask=torch.nn.functional.pad(focus,(0,t-focus.size(1)))
    assert mask.shape==(n,t) and not (mask&blank).any()
    value_mask=mask.unsqueeze(-1)
    deposit=b*value_mask
    surviving=f*value_mask
    m=surviving.transpose(1,2)@v
    e=each*value_mask
    direct=e.sum(1)
    strength=(q[:,None,:]*surviving)
    per=coeff*mask
    metrics=dict(pieces=mask.sum(1),deposit=total(deposit),surviving=total(surviving),
            survival=keep(total(surviving),total(deposit)),cue=total(q),
            signed=per.sum(1),target_mass=total(m),
            signed_cos=keep(per.sum(1),total(q)*total(surviving.sum(1))),
            abs_alignment=keep(per.abs().sum(1),strength.abs().sum((1,2))),
            row_cancel=1.-keep(per.abs().sum(1),strength.abs().sum((1,2))),
            echo=total(echo),value_sum=total(direct),
            value_abs=e.norm(dim=2).sum(1),initial=total(carry),
            opposition=(direct*(echo-direct)).sum(1),
            net_change=total(echo)-total(echo-direct),
            other=total(echo-direct),absolute=each.norm(dim=2).sum(1)+total(carry))
    z=metrics["value_abs"]
    metrics["piece_cancel"]=torch.where(z>0,1.-keep(total(direct),z),torch.zeros_like(z))
    metrics["row_cancel"]=torch.where(strength.abs().sum((1,2))>0,metrics["row_cancel"],0.)
    assert all(torch.isfinite(x).all() and x.shape==(n,) for x in metrics.values())
    return m,metrics,test


def modify(state,n,remove,replace):
    assert n in (1,2)
    bank,latch=state[-n]
    z=bank.double()+replace.flatten(1)-remove.flatten(1)
    count=(z.abs()>1).sum(1)
    out=list(state)
    out[-n]=(z.clamp(-1.,1.).to(bank),latch)
    return tuple(out),count.tolist()
