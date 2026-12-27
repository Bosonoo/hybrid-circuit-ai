"""WORDSPOT. Change only visible item spelling weights inside BOOKCLOTH."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from threader_cell import torch,F,ADDR
from latchkey_cell import resonance,offset
from brocade_cell import m,WIDTH,CHOICES
from bookcloth_cases import MODES
import threader_cell as prior

VIEWS=("ordinary","displaced","evidence")
ADDED=WIDTH*m.BITS
assert ADDED==160


def empty(bank):return bank.new_zeros(len(bank),ADDR+ADDED)


def contact(floor,layer,memory,seen,subject,variant="both",check=False,*,view):
    assert view in VIEWS
    assert variant in MODES and layer is not None
    old,word=subject.split((ADDR,ADDED),1)
    addr,prob,q,route=floor.activity(seen)
    pending=prob@seen[1]-(addr@memory)*prob.sum(-1,keepdim=True)
    after=(memory+addr.transpose(1,2)@pending).clamp(-1.,1.)
    base,key,prime,marks=layer.current(seen,addr,q,old)
    p,y,write=marks
    words=seen[1][:,:,ADDR:ADDR+ADDED]
    search=torch.cat((word[:,None],words),1)
    fresh=(y[:,None]@search).squeeze(1)
    nxt=word+write*(fresh-word)
    keep=torch.cat((key,nxt),1)
    # Keep the ordinary question and the address update identical. The two
    # temporary return paths change the read at the current owner edge only.
    level=offset(resonance(torch.cat((old[:,None],addr),1),memory))/16.
    visible=(level[:,1:]*seen[2]).amax(1,True)
    gain=level[:,:1]*(1.-visible)*p[:,:1]
    query=base+gain*(old-base)if variant in ("address","both")else base
    mode=route+floor.evidence(memory,query,route)
    _,two=floor.return_signal(memory,query,mode)
    score=(addr@base.unsqueeze(-1)).squeeze(-1)*12.
    valid=seen[2]
    local=level[:,1:]*16.
    n=valid.sum(1,True)
    nxt_idx=(torch.arange(valid.size(1),device=score.device)[None]+1)%n
    reverse=local.gather(1,nxt_idx)
    change=(torch.zeros_like(local),reverse,local)[VIEWS.index(view)]
    focus=(score+change).masked_fill(~valid,-1.e4)
    item=(focus.softmax(1).unsqueeze(1)@seen[1][:,:,ADDR:]).view(len(memory),m.COUNT,m.BITS)
    item=item[:,:WIDTH]
    if variant in ("word","both"):
        item=item+gain.unsqueeze(-1)*(word.reshape(-1,WIDTH,m.BITS)-item)
    traces=torch.cat((item[:,None],two[:,:,:WIDTH]),1).reshape(len(memory),CHOICES,m.BITS)
    signals=F.normalize(traces,dim=-1,eps=.05)
    if check and view=="ordinary":
        assert 0<=gain.min()and gain.max()<=1. and nxt.abs().max()<=1.00001
        assert torch.isfinite(signals).all()and key.norm(dim=1).max()<=1.0001
        u,(sig,v),(a,b,t),previous,r,record=prior.contact(floor,layer,memory,seen,old)
        assert all(torch.equal(l,h)for l,h in zip((u,a,b,t,previous,r,*record),
                             (after,prob,focus,base,key,prime,*marks),strict=True))
        if variant=="base" or not gain.any():
            assert torch.equal(sig,signals)and torch.equal(v,mode)
        if variant in ("base","word"):assert torch.equal(sig[:,WIDTH:],signals[:,WIDTH:])
        if variant in ("base","address"):assert torch.equal(sig[:,:WIDTH],signals[:,:WIDTH])
    return after,(signals,mode),(prob,focus,query),keep,prime,marks,gain
