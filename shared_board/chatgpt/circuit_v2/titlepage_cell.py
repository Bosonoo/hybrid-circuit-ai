"""Controlled pre-emission readings. No new parameters or fitted probe."""
from pathlib import Path
import sys
import math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import torch.nn.functional as F
from titlepage_cases import sheet,stamp,FORKS

CONDITIONS=("intact","sham","blank","disabled","opposite","same")
TOL=.0001


def matrix(rows):
    length=max(map(len,rows))
    return torch.tensor([[0]*(length-len(row))+row for row in rows],dtype=torch.long)


def strength(v,x,y,mask):
    r=v.double()
    q=r.masked_fill(~mask,-torch.inf)
    assert r.ndim==1 and len(r)==4096 and torch.isfinite(r).all() and mask[3]
    p=r.softmax(0)
    a=q.softmax(0)
    margin=float(r[x]-r[y])
    return dict(margin=margin,win=int(margin>TOL),tie=int(abs(margin)<=TOL),
       rank=1+int((r>r[x]).sum()),peers=int((r==r[x]).sum()),top=int(r.argmax()==x),
       legal=int(mask[x]),rival_legal=int(mask[y]),prob=float(p[x]),rival=float(p[y]),
       stop=float(p[3]),out=float(a[x]),counter=float(a[y]),idle=float(a[3]),
       allowed_rank=1+int((q>q[x]).sum())if mask[x]else 0,allowed_top=int(q.argmax()==x))


def teacher(net,proposal,rows):
    data=[]
    taps=net.intent.teacher(proposal).double().split((12,12,12,7),1)
    for d,case in enumerate(rows[:4]):
        item={}
        for k,t,y in zip(("name","tool","place","intent"),taps,
                 (case["person"],case["tool"],case["j"],2),strict=True):
            out=t[d]
            item[k+"_head"]=int(out.argmax()==y)
            item[k+"_prob"]=float(out.softmax(0)[y])
            if k in ("name","tool"):
                opposite=case["alt_person" if k=="name" else "alt_tool"]
                gap=float(out[y]-out[opposite])
                item[k+"_margin"]=gap
                item[k+"_pref"]=int(gap>TOL)
        data.append(item)
    return data


def signal(net,last,prev,proposal,mute=False):
    state=prev[:-1]+((prev[-1][0],proposal),)
    hook=None
    if mute:
        hook=net.intent.returning.register_forward_hook(lambda m,p,z:torch.zeros_like(z))
    try:
        v,after,p,h=net.stage(last,state,True)
        assert torch.equal(after[-1][-1],proposal)and torch.equal(p[:,0],proposal)
        return v[:,0],h[:,0],after
    finally:
        if hook is not None:hook.remove()


@torch.no_grad()
def run(net,tok,mask,form,j,practice=False):
    owners,rows=sheet(tok,form,j,practice)
    n=len(rows)
    # In every branch the last choice is made on the same running model.
    # Left zeros use the same initial reset convention as the live reader.
    x=matrix([r["previous"]for r in rows])
    initial=net.initial(n)
    _,past,_,_=net.stage(x[:,:-1],initial,True)
    state=past[-1][-1]
    assert state.shape==(12,128)
    # Independently verify that the proposal is held after the owner's
    # final boundary even when the reply prefixes have unequal lengths.
    contact=matrix(owners)
    _,start,_,_=net.stage(contact,net.initial(4),True)
    p0=start[-1][-1]
    drift=float((p0.repeat(3,1)-state).abs().max())
    assert drift<.0001,("unstable",drift)
    heads=teacher(net,p0,rows)
    k=torch.tensor([r["change"]for r in rows])
    order=torch.arange(n)
    subsets=dict(intact=state,sham=state.clone(),blank=torch.zeros_like(state),
                  disabled=state,opposite=state[order^k],same=state[order^k^2])
    v0,h0,native=signal(net,x[:,-1:],past,state,True)
    assert torch.isfinite(v0).all()
    gain=torch.tanh(net.intent.here(h0).float())
    weight=net.writer.base.embedding.weight
    outcomes=[{}for _ in rows]
    normal=None
    error=0.
    for name,p in subsets.items():
        score,h,after=signal(net,x[:,-1:],past,p,name=="disabled")
        if name=="intact":normal=score
        if name=="sham":assert torch.equal(normal,score)
        if name in ("blank","disabled"):assert torch.equal(v0,score)
        for a,b in zip(after[:-1],native[:-1],strict=True):
            assert all(torch.equal(l,r)for l,r in zip(a,b,strict=True))
        assert torch.equal(after[-1][0],native[-1][0])
        # The return current adds before the vocabulary projection.
        # The parent and echo currents have no access to the held trace.
        y=net.intent.there(p).float().tanh()
        move=2.*torch.tanh(.5*net.intent.returning(gain*y).float())
        if name=="disabled":move=torch.zeros_like(move)
        expected=v0+F.linear(move,weight)
        gap=float((expected-score).abs().max())
        actual=float((h0+move-h).abs().max())
        assert gap<.0002 and actual<.00001,(name,gap,actual)
        error=max(gap,error)
        for q,row in enumerate(rows):
            outcomes[q][name]=strength(score[q],row["correct"],row["other"],mask)
    public=[]
    for row,measure in zip(rows,outcomes,strict=True):
        head={k:v for k,v in row.items()if k not in ("correct","other","previous")}
        public.append(dict(**head,**heads[row["d"]],tests=measure))
    return dict(source=stamp(x.tolist()),size=int(x.numel()),error=error,drift=drift,rows=public)
