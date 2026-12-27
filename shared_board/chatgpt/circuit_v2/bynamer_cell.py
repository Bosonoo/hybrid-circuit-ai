"""BYNAMER. Common competition over current and carried contacts before settling."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import byname_cell as fixed
from byname_cell import torch,ADDR,m,F,WIDTH,CHOICES,empty,ADDED,project,read,amount
from bynamer_cases import METHODS
from latchkey_cell import resonance,offset


def compete(keys,spelling,valid,query,memory,method):
    assert method in METHODS and keys.shape[:2]==valid.shape==spelling.shape[:2]
    unit=F.normalize(keys,dim=-1,eps=1.e-5)
    theta=(unit@F.normalize(query,dim=-1,eps=1.e-5).unsqueeze(-1)).squeeze(2)
    strength=offset(resonance(keys,memory)).masked_fill(~valid,0.)
    level=strength.amax(1,True)
    pos=torch.arange(valid.size(1),device=valid.device)[None,:]
    displacement=(pos+1)%valid.sum(1,True).clamp_min(1)
    moved=strength.gather(1,displacement)
    extra=level if method=="flat"else moved if method=="moved"else strength
    mass=(12.*theta+extra).masked_fill(~valid,-1.e4).softmax(1)
    selected=F.normalize((mass[:,None]@unit).squeeze(1),dim=-1,eps=1.e-5)
    text=(mass[:,None]@spelling).squeeze(1)
    return selected,text,mass,level/16.


def mix(floor,memory,seen,subject,original,method,check=False):
    after,(base,mode),trace,keep,prime,marks,gain=original
    prob,focus,query=trace
    old,word=subject.split((ADDR,ADDED),1)
    p,y,write=marks
    addr,_,_,route=floor.activity(seen)
    words=seen[1][:,:,ADDR:ADDR+ADDED]
    keys=torch.cat((old[:,None],addr),1)
    spelling=torch.cat((word[:,None],words),1)
    # Old is the leading candidate. A cold start contains zeros there, and
    # receives no bonus. The padding mask is independent of examination labels.
    valid=F.pad(seen[2],(1,0),value=True)
    choice,text,mass,power=compete(keys,spelling,valid,query,memory,method)
    if method!="old":
        normalized=F.normalize(query+power*(choice-query),dim=-1,eps=1.e-5)
        query=torch.where(power>0,normalized,query)
        mode=route+floor.evidence(memory,query,route)
        _,two=floor.return_signal(memory,query,mode)
        item=base[:,:WIDTH]
        top=F.normalize(item+power[:,:,None]*(text.view(-1,WIDTH,m.BITS)-item),dim=-1,eps=.05)
        other=F.normalize(two[:,:,:WIDTH].reshape(len(memory),-1,m.BITS),dim=-1,eps=.05)
        candidate=torch.cat((top,other),1)
        base=torch.where((power>0)[:,:,None],candidate,base)
        if method!="read":
            proposed=subject+write*(torch.cat((choice,text),1)-subject)
            keep=keep+power*(proposed-keep)
    if check:
        assert torch.isfinite(base).all()and torch.isfinite(mode).all()
        assert (mass[~valid]==0).all()and 0.<=power.min()and power.max()<=1.
        assert torch.allclose(mass.sum(1),torch.ones_like(power[:,0]),atol=1.e-5)
        assert keep[:,:ADDR].norm(dim=1).max()<=1.0001 and keep[:,ADDR:].abs().max()<=1.0001
        if method in ("read","old"):assert torch.equal(keep,original[3])
        assert torch.equal(keep[write[:,0]==0],subject[write[:,0]==0])
    return (after,(base,mode),(prob,focus,query),keep,prime,marks,gain),mass,power


def contact(floor,layer,memory,seen,subject,variant="both",way="settle",method="both",donor=None,check=False):
    original=fixed.ordinary.contact(floor,layer,memory,seen,subject,variant,check=check)
    mixed,mass,strength=mix(floor,memory,seen,subject,original,method,check)
    after,(base,mode),trace,keep,prime,marks,gain=mixed
    raw=read(memory,trace[2])
    signals,steps,count,power=project(base,raw,way,donor)
    return (after,(signals,mode),trace,keep,prime,marks,gain),dict(
          raw=raw,shift=steps,count=count,power=power,focus=mass,evidence=strength)
