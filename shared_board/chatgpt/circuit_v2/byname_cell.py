"""BYNAME. Give the existing spelling contacts a chance to follow a longer association.

No test labels, spellings, vocabularies, positions or requested counts here.
The examiner supplies displacements only in the offset control.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bookcloth_cell as ordinary
from bookcloth_cell import torch,ADDR,m,F,WIDTH,CHOICES,empty,ADDED
from byname_cases import WAYS
LENGTH=4
LEVEL=.55


def read(memory,query):
    q=query
    values=[]
    for _ in range(LENGTH):
        x=(q[:,None,:]@memory).squeeze(1)
        values.append(x)
        q=F.normalize((3.*x[:,:ADDR]).tanh(),dim=-1,eps=1.e-4)
    return torch.stack(values,1)


def amount(raw):
    strength=raw[:,:,:ADDR].square().mean(-1).sqrt()
    valid=(strength>=LEVEL).long().cumprod(1).sum(1)
    return valid,strength


def project(unshifted,raw,way,donor=None):
    assert way in WAYS and (way=="offset")== (donor is not None)
    n=len(raw)
    assert raw.shape==(n,LENGTH,m.VALUE)and unshifted.shape==(n,CHOICES,m.BITS)
    count,power=amount(raw)
    normal=count.new_zeros(n)
    shift=dict(base=normal,once=normal+1,settle=(count-2).clamp_min(0))
    if donor is not None:
        assert donor.shape==(n,)and donor.dtype==torch.long
        shift["offset"]=(donor-2).clamp_min(0)
    start=shift[way]
    sources=raw[:,:,ADDR:].reshape(n,LENGTH,m.COUNT,m.BITS)[:,:,:WIDTH]
    slots=(start[:,None]+torch.arange(-1,2,device=raw.device)).clamp(0,LENGTH-1)
    chosen=sources[torch.arange(n,device=raw.device)[:,None],slots]
    signal=F.normalize(chosen.reshape(n,CHOICES,m.BITS),dim=-1,eps=.05)
    result=torch.where((start>0)[:,None,None],signal,unshifted)
    return result,start,count,power


def contact(floor,layer,memory,seen,subject,variant="both",way="settle",donor=None,check=False):
    status=ordinary.contact(floor,layer,memory,seen,subject,variant,check=check)
    after,(base,mode),trace,keep,prime,marks,gain=status
    raw=read(memory,trace[2])
    signal,steps,count,power=project(base,raw,way,donor)
    if check:
        assert torch.equal(signal[steps==0],base[steps==0])and torch.isfinite(signal).all()
        assert (steps>=0).all()and (steps<=2).all()and raw.isfinite().all()
        if way=="base":assert torch.equal(signal,base)
    return (after,(signal,mode),trace,keep,prime,marks,gain),dict(raw=raw,shift=steps,count=count,power=power)
