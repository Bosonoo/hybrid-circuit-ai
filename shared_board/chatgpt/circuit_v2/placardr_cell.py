"""PLACARDR. Vary the immediate and stored shares without changing state or read permission."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sluicer_cell as site
from sluice_cell import prior,emphasize,torch
from placardr_cases import MODES


def amount(d,m):
    if m=="plain":return d
    if m=="boost":return emphasize(d)
    if m=="steep":return d.square()/(d.square()+(1.-d).square())
    if m=="knee":return emphasize(d.square())
    if m=="only":return torch.ones_like(d)
    if m=="past":return torch.zeros_like(d)
    raise ValueError(m)


def mix(base,read,d,signal,echo,m):
    return base+(read*(amount(d,m)-d))[:,:,None]*(signal-echo)


def compare(floor,layer,reader,bank,seen,subject):
    x,obs,record=site.step(floor,layer,reader,bank,seen,subject,"site")
    usual,recorded=prior(floor,layer,reader,bank,seen,subject,"conflict")
    assert all(torch.equal(a,b)for a,b in zip(obs,recorded,strict=True))
    assert torch.equal(usual[3],x[3])and torch.equal(usual[1][1],x[1][1])
    _,_,path,echo,direct,_=obs
    read,_,signal=x[-1][5:]
    assert torch.equal(path,read*(1.-direct))
    answers={m:mix(usual[1][0],read,direct,signal,echo,m)for m in MODES}
    assert torch.equal(answers["boost"],x[1][0])
    assert torch.equal(answers["plain"],usual[1][0])
    assert all(a.isfinite().all()for a in answers.values())
    return x,obs,answers
